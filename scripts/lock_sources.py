"""Refresh upstream object versions in a scratch directory. Review before replacing sources/."""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from atompile.catalog import Catalog, Shard, Source, hub_object
from nanollm.reference import ARCHIVE_SHA256, REVISION, URL

# Hand-picked inputs. No benchmark validation or test split is used to train the designer.
COLABFIT = {
    "carbon": {
        "carbon-amorphous": "aC_JCP_2023_train",
        "carbon-x": "carbon_X",
        "carbon-gap": "Carbon_GAP_JCP_2020",
        "carbon-gardner": "C_Gardner_2022",
        "carbon-wen": "C_NPJ2020",
        "carbon-layers": "Carbon_allotrope_multilayer_graphene_graphite_PRB2019",
        "carbon-chimes": "ChIMES_C_2.0-Small_2025",
        "carbon-24": "carbon-24_unique_with_enantiomorphs",
        "graphene-adatoms": "adatoms_on_single-layer_graphene_PRR2021",
        "graphene-d2": "Graphene-hBN_and_Graphene-Graphene_DFT_D2",
        "graphene-d3": "Graphene-hBN_and_Graphene-Graphene_DFT_D3",
        "graphene-qmc": "Graphene-hBN_and_Graphene-Graphene_QMC",
        "md22-tube": "MD22_double_walled_nanotube",
        "md22-cage": "MD22_buckyball_catcher",
    },
    "solids": {
        "alex-1d": "Alexandria_geometry_optimization_paths_PBE_1D",
        "alex-2d": "Alexandria_geometry_optimization_paths_PBE_2D",
        "silicon-nitride": "SAIT_semiconductors_ACS_2023_SiN_train",
        "vacancies": "discrepencies_and_error_metrics_NPJ_2023_vacancy_enhanced_training_set",
        "polymers": "JARVIS-Polymer-Genome",
        "stacking-faults": "Al_Cu_Mg_GSFE_JMPS2019",
        "silicon": "Si_JCP_2017",
        "silica": "Silica_NPJCM_2022",
        "sialti": "Si_Al_Ti_Seko_PRB_2019_train",
        "aluminum": "ANI-Al_NC2021-train",
        "copper": "Cu_FHI-aims_NPJCM_2021",
        "iron-np": "Fe_nanoparticles_PRB_2023",
        "brass-np": "alpha_brass_nanoparticles",
        "hea25": "HEA25S_high_entropy_alloys",
        "jarvis-layers": "JARVIS_2DMatPedia",
        "mad-r2scan": "Massive_Atomic_Diversity_MAD-1.5_r2SCAN_Train",
        "mad-pbe": "Massive_Atomic_Diversity_MAD-1.5_PBE",
    },
    "molecules": {
        "collisions": "COLL_train",
        "nonbonded": "N_O_F_columns_non-bonded_vdW_potential_JCP2023",
        "omol25": "OMol25_train",
        "ani1x": "ANI-1x",
        "ani2x": "ANI-2x-wB97X-631Gd",
        "qm24": "Vector-QM24_DFT_all",
        "omc25": "Open_Molecular_Crystals_2025_OMC25_train",
    },
    "surfaces": {"oc22": "OC22-S2EF-Train", "oc25": "Open_Catalyst_2025_OC25_Train"},
    "omat24": {
        **{
            f"omat-{t}-{p}": f"OMat24_train_aimd_from_PBE_{t}_{p}"
            for t in (1000, 3000)
            for p in ("npt", "nvt")
        },
        **{
            f"omat-rattle-{t}": f"OMat24_train_rattled_{t}" for t in ("300", "500", "1000", "relax")
        },
        **{
            f"omat-sample-{t}": f"OMat24_train_rattled_{t}_subsampled"
            for t in ("300", "500", "1000")
        },
    },
}
# The data from these entire studies are reserved for external validation.
AUDIT = {"graphene-qmc", "md22-tube", "md22-cage"}
LEMAT = {
    "lemat-traj": (
        "LeMaterial/LeMat-Traj",
        "trajectory",
        "LeMaterial, including Alexandria, Materials Project and OQMD. https://huggingface.co/datasets/LeMaterial/LeMat-Traj",
    ),
    "lemat-rho": (
        "LeMaterial/LeMat-Rho",
        "density",
        "LeMaterial, LeMat-Rho. https://huggingface.co/datasets/LeMaterial/LeMat-Rho",
    ),
}
OC20 = {
    "train_all": (241150924800, "12a7087bfd189a06ccbec9bc7add2bcd"),
    "md": (44959424854, "9fed845aaab8fb4bf85e3a8db57796e0"),
    "rattled": (30561582386, "40431149b27b64ce1fb40cac4e2e064b"),
}


def get(client, url, *, header=False):
    for delay in (1, 2, 4, 8, None):
        try:
            response = client.request("HEAD" if header else "GET", url)
            response.raise_for_status()
            return response.headers if header else response.content
        except httpx.HTTPError:
            if delay is None:
                raise
            time.sleep(delay)


def metadata(client, cache, name, url):
    path = cache / (name + ".json")
    if not path.exists():
        b = get(client, url)
        json.loads(b)
        path.write_bytes(b)
    return json.loads(path.read_bytes())


def hub(client, cache):
    for family, choices in [*COLABFIT.items(), ("materials", LEMAT)]:
        for name, choice in choices.items():
            if family == "materials":
                repo, reader, credit = choice
            else:
                repo, reader, credit = f"colabfit/{choice}", "colabfit", None
            data = metadata(
                client,
                cache,
                repo.replace("/", "--"),
                f"https://huggingface.co/api/datasets/{repo}?blobs=true",
            )
            if data["gated"] or data["id"] != repo or not re.fullmatch("[a-f0-9]{40}", data["sha"]):
                raise ValueError(f"Unexpected repository version or access policy for {repo}")
            origin = f"https://huggingface.co/datasets/{repo}"
            if not credit:
                description = " ".join(data["description"].split())
                match = re.search(r"Cite this dataset (.+?) https://doi.org/([^ ]+)", description)
                credit = f"{repo}. {origin}"
                if match:
                    credit = (
                        match[1]
                        + " "
                        + ("https://doi.org/" + match[2] if match[2].startswith("10.") else origin)
                    )
            source = Source(
                name,
                family,
                reader,
                data["cardData"]["license"],
                origin,
                data["sha"],
                credit,
                "audit" if name in AUDIT else "pool",
            )
            n = 0
            for f in data["siblings"]:
                path = f["rfilename"]
                if not path.endswith(".parquet"):
                    continue
                if reader == "colabfit" and not path.startswith("co/"):
                    continue
                # Avoid counting multiple representations of identical density grids.
                if reader == "density" and not path.startswith("adaptive-grid/"):
                    continue
                if reader == "trajectory" and not path.startswith("compatible_"):
                    continue
                yield hub_object(source, path, f["size"], f["lfs"]["sha256"])
                n += 1
            if not n:
                raise ValueError(f"No data objects for {repo}")


def pubchemqc(client, cache):
    # A single chemical subset per computational method. Other folders in
    # these repositories are overlapping selections of the same calculations.
    for method, folder, authors, doi in (
        ("b3lyp", "b3lyp_pm6", "Nakata and Maeda", "10.1021/acs.jcim.3c00899"),
        ("pm6", "pm6opt", "Nakata, Shimazaki, Hashimoto and Maeda", "10.1021/acs.jcim.0c00740"),
    ):
        repo = f"molssiai-hub/pubchemqc-{method}"
        data = metadata(
            client,
            cache,
            repo.replace("/", "--"),
            f"https://huggingface.co/api/datasets/{repo}?blobs=true",
        )
        if (
            data["gated"]
            or data["id"] != repo
            or data["cardData"]["license"] != ["cc-by-4.0"]
            or not re.fullmatch("[a-f0-9]{40}", data["sha"])
        ):
            raise ValueError(f"Review PubChemQC access and terms for {method}")
        source = Source(
            f"pcq-{method}",
            "pubchemqc",
            "pcq",
            "cc-by-4.0",
            f"https://huggingface.co/datasets/{repo}",
            data["sha"],
            f"{authors}. PubChemQC {method.upper()}, CHNOPS F Cl 300 no salt. "
            f"MolSSI AI Hub conversion. https://doi.org/{doi}",
        )
        count = 0
        for obj in data["siblings"]:
            file = obj["rfilename"]
            if not re.fullmatch(
                rf"data/{folder}_chnopsfcl300nosalt/train/\d{{9}}-\d{{9}}\.json", file
            ):
                continue
            if obj["size"] != obj["lfs"]["size"]:
                raise ValueError("Inconsistent PubChemQC object size")
            yield hub_object(source, file, obj["size"], obj["lfs"]["sha256"])
            count += 1
        if not count:
            raise ValueError(f"No {method} calculations")


def archives(client, cache):
    mp = metadata(client, cache, "phonons-new", "https://zenodo.org/api/records/24510482")
    md = mp["metadata"]
    source = Source(
        "mp-phonons",
        "lattice",
        "phonon",
        md["license"]["id"],
        "https://doi.org/" + md["doi"],
        str(mp["id"]),
        "Sahasrabuddhe et al., Materials Project Harmonic Phonon Dataset v1.2, https://doi.org/"
        + md["doi"],
    )
    for f in mp["files"]:
        if f["key"].endswith(".tar"):
            yield Shard(source, f["key"], f["size"], f["checksum"], f["links"]["self"])
    qm = metadata(client, cache, "qm9-density", "https://data.caltech.edu/api/records/7vr2f-0r732")
    source = Source(
        "qm9-density",
        "electrons",
        "qm9",
        qm["metadata"]["rights"][0]["id"],
        "https://doi.org/10.22002/7vr2f-0r732",
        qm["id"],
        "Li, Sharir, Yuan and Chan, QM9 DFT Electron Density. https://doi.org/10.22002/7vr2f-0r732",
    )

    # Caltech publishes sizes and multipart tags. Pin each tag for change detection
    # and independently recompute it over local 5 MiB chunks in verify().
    def qm_shard(f):
        url = f["links"]["content"]
        path = cache / (f["key"] + ".etag")
        if not path.exists():
            h = get(client, url, header=True)
            if int(h["content-length"]) != f["size"]:
                raise ValueError(f"Size mismatch for {url}")
            path.write_text(h["etag"].strip('"'))
        return Shard(source, f["key"], f["size"], "etag:" + path.read_text().strip(), url)

    with ThreadPoolExecutor(3) as pool:
        yield from pool.map(qm_shard, qm["files"]["entries"].values())
    for suffix, (size, md5) in OC20.items():
        origin = (
            "https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc20.md"
        )
        source = Source(
            "oc20-" + suffix.replace("_all", ""),
            "interfaces",
            "oc20",
            "cc-by-4.0",
            origin,
            "OC20-S2EF",
            "Chanussot et al. The Open Catalyst 2020 Dataset and Community Challenges. https://doi.org/10.1021/acscatal.0c04525",
        )
        path = "s2ef_" + suffix + ".tar"
        yield Shard(
            source,
            path,
            size,
            "md5:" + md5,
            "https://dl.fbaipublicfiles.com/opencatalystproject/data/" + path,
        )
    source = Source(
        "moore",
        "machines",
        "mmp",
        "mit",
        "https://github.com/mooreth/Diamond_Machine_Parts",
        REVISION,
        "Tom Moore, Diamond Machine Parts. MIT notice bundled in third_party.",
        "reference",
    )
    yield Shard(source, "diamond.zip", 131712399, "sha256:" + ARCHIVE_SHA256, URL)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".local/lock-metadata"))
    p.add_argument("--out", type=Path, default=Path(".local/proposed-sources"))
    p.add_argument("--hub-only", action="store_true")
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with httpx.Client(timeout=45, follow_redirects=True) as client:
        shards = list(hub(client, args.cache))
        shards.extend(pubchemqc(client, args.cache))
        if not args.hub_only:
            shards.extend(archives(client, args.cache))
    c = Catalog(shards)
    c.write(args.out)
    print(
        f"{len(c.sources)} sources, {len(shards)} objects, {sum(x.size for x in shards):,} catalog bytes"
    )


if __name__ == "__main__":
    main()
