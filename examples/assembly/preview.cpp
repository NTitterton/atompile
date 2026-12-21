// Orthographic atom plot of adjusted.xyz. Build with c++ -O3 -std=c++17 -pthread preview.cpp -lz -o preview
// Run ./preview < adjusted.xyz > adjusted.png. Only the element and rotor set the color.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <zlib.h>

namespace {
using Byte = unsigned char;
using Vec = std::array<double, 3>;
Vec operator+(Vec a, Vec b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec operator-(Vec a, Vec b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec operator*(Vec a, double s) { return {s*a[0], s*a[1], s*a[2]}; }
double dot(Vec a, Vec b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
Vec unit(Vec v) { return v * (1 / std::sqrt(dot(v,v))); }
Vec cross(Vec a, Vec b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

struct Site { Vec center, color; double radius; };
std::vector<Site> atoms;
struct Ray {
    Vec origin, dir, inv;
    Ray(Vec o, Vec d) : origin(o), dir(d), inv{1/d[0],1/d[1],1/d[2]} {}
};
struct Box {
    Vec low{1e6,1e6,1e6}, high{-1e6,-1e6,-1e6};
    int first, end, right = -1;
};
std::vector<Box> tree;

// Median split along the longest axis. The left child always follows its parent.
int build(int first, int end) {
    int id = int(tree.size());
    Box b;
    b.first = first;
    b.end = end;
    for (int i=first; i<end; ++i) {
        auto &a = atoms[i];
        for (int k=0; k<3; ++k) {
            b.low[k] = std::min(b.low[k], a.center[k]-a.radius);
            b.high[k] = std::max(b.high[k], a.center[k]+a.radius);
        }
    }
    tree.push_back(b);
    if (end-first>6) {
        Vec span = b.high-b.low;
        int k = int(std::max_element(span.begin(), span.end())-span.begin());
        int mid = (first+end)/2;
        std::nth_element(atoms.begin()+first, atoms.begin()+mid, atoms.begin()+end,
                         [k](auto &a, auto &b){return a.center[k]<b.center[k];});
        build(first, mid);
        int right = build(mid, end);
        tree[id].right = right;
    }
    return id;
}

bool trace(const Ray &r, int id, double &depth, int *nearest=nullptr) {
    const Box &b = tree[id];
    double lo=0, hi=depth;
    for (int k=0; k<3; ++k) {
        double u = (b.low[k]-r.origin[k])*r.inv[k], v = (b.high[k]-r.origin[k])*r.inv[k];
        lo = std::max(lo,std::min(u,v));
        hi = std::min(hi,std::max(u,v));
    }
    if (hi<lo) return false;
    if (b.right>=0) {
        bool left = trace(r,id+1,depth,nearest);
        if (left && !nearest) return true;
        return trace(r,b.right,depth,nearest) || left;
    }
    bool hit=false;
    for (int i=b.first; i<b.end; ++i) {
        const auto &a = atoms[i];
        Vec delta = a.center-r.origin;
        double u=dot(delta,r.dir);
        double gap=a.radius*a.radius-dot(delta,delta)+u*u;
        if (gap<=0) continue;
        double t=u-std::sqrt(gap);
        if (t>1e-6 && t<depth) {
            if (!nearest) return true;
            *nearest=i;
            depth=t;
            hit=true;
        }
    }
    return hit;
}

// Cosine-weighted sky visibility plus a wide light above the mesh.
Vec illuminate(Vec p, Vec n, Vec base, int samples, double phase) {
    Vec u=unit(cross(n,std::abs(n[2])<.95? Vec{0,0,1} : Vec{1,0,0})), v=cross(n,u);
    Vec light=unit({-.43,.70,.64});
    double sky=0, sun=0;
    for (int j=0; j<samples; ++j) {
        double f=(j+.5)/samples, phi=j*2.399963229728653+phase;
        Vec offset=(u*std::cos(phi)+v*std::sin(phi))*std::sqrt(f);
        Vec ray=offset+n*std::sqrt(1-f);
        double far=19;
        if (!trace(Ray(p,ray),0,far)) sky+=1;
        Vec key=unit(light+offset*.38);
        double angle=dot(key,n);
        far=160;
        if (angle>0 && !trace(Ray(p,key),0,far)) sun+=angle;
    }
    sky/=samples;
    sun/=samples;
    double shine=std::pow(std::max(0.,dot(n,unit(light+Vec{0,0,1}))),28);
    double edge=std::pow(1-std::max(0.,n[2]),3);
    double a=.041 + sky*(.50+.14*n[1]) + .64*sun;
    return base*a + Vec{.94,.98,1}*(.42*shine*sun+.105*edge*sky);
}

void number(Byte *p, unsigned n) {
    for (int i=3; i>=0; --i) {p[i]=Byte(n); n>>=8;}
}
void chunk(const char *tag, const std::vector<Byte> &data) {
    Byte bytes[4];
    number(bytes, unsigned(data.size()));
    std::cout.write((char*)bytes,4).write(tag,4);
    auto sum=crc32(0,(const Byte*)tag,4);
    if (!data.empty()) {
        std::cout.write((const char*)data.data(),data.size());
        sum=crc32(sum,data.data(),unsigned(data.size()));
    }
    number(bytes,unsigned(sum));
    std::cout.write((char*)bytes,4);
}
void write_png(int w, int h, const std::vector<Byte> &image) {
    std::cout.write("\x89PNG\r\n\x1a\n",8);
    std::vector<Byte> header(13);
    number(header.data(),w);
    number(header.data()+4,h);
    header[8]=8;
    header[9]=6;
    chunk("IHDR",header);
    uLongf size=compressBound(image.size());
    std::vector<Byte> data(size);
    if (compress2(data.data(),&size,image.data(),image.size(),9)!=Z_OK)
        throw std::runtime_error("Compression failed");
    data.resize(size);
    chunk("IDAT",data);
    chunk("IEND",{});
}
} // namespace

int main(int argc, char **argv) {
    bool proof = argc>1 && std::string(argv[1])=="--proof";
    int w=proof ? 900 : 2000, samples=proof ? 6 : 48, grid=proof ? 1 : 2;
    Vec eye=unit({.20,-1,1.22});
    Vec right=unit(cross(Vec{0,0,1},eye)), up=cross(eye,right);
    std::string header;
    int n=0;
    if (!(std::cin>>n)) throw std::runtime_error("Missing atom count");
    std::getline(std::cin,header);
    std::getline(std::cin,header);
    if (n!=15104 || header!="AtomPile | angstrom | driver sites 1-4406, follower sites 4407-15104")
        throw std::runtime_error("Expected adjusted.xyz");
    int hydrogens=0;
    for (int i=0; i<n; ++i) {
        Vec p;
        char z;
        if (!(std::cin>>z>>p[0]>>p[1]>>p[2]) || (z!='H' && z!='C') || !(dot(p,p)<1e5))
            throw std::runtime_error("Invalid site");
        hydrogens+=z=='H';
        if ((i==4405 && hydrogens!=1326) || (i==n-1 && hydrogens!=4528))
            throw std::runtime_error("Incorrect assembly composition");
        Vec carbon=i<4406 ? Vec{.016,.34,.49} : Vec{.90,.26,.041};
        Vec color=z=='H' ? carbon*.34+Vec{.51,.55,.56} : carbon;
        atoms.push_back({{dot(p,right),dot(p,up),dot(p,eye)},color,z=='H' ? .47 : .85});
    }
    build(0,n);
    Vec span=tree[0].high-tree[0].low, center=(tree[0].high+tree[0].low)*.5;
    double scale=(span[0]+7)/w;
    int h=int(std::ceil((span[1]+6)/scale));
    std::vector<Byte> pixels((4*w+1)*h,0);
    std::atomic<int> next{0};
    auto row=[&] {
        for (int y; (y=next++)<h;) {
            for (int x=0; x<w; ++x) {
                int covered=0;
                Vec c{};
                for (int a=0; a<grid; ++a) for (int b=0; b<grid; ++b) {
                    double sx=(x+(a+.5)/grid-w*.5)*scale, sy=(h*.5-y-(b+.5)/grid)*scale;
                    Ray r(center+Vec{sx,sy,220}, {1e-15,1e-15,-1});
                    double depth=450;
                    int i=-1;
                    if (!trace(r,0,depth,&i)) continue;
                    Vec p=r.origin+r.dir*depth, normal=unit(p-atoms[i].center);
                    double phase=.724*(x*grid+a)+1.378*(y*grid+b);
                    c=c+illuminate(p,normal,atoms[i].color,samples,phase);
                    ++covered;
                }
                if (!covered) continue;
                auto dst=pixels.data()+(4*w+1)*y+4*x+1;
                for (int k=0; k<3; ++k)
                    dst[k]=Byte(255*std::pow(std::clamp(c[k]/covered,0.,1.),1/2.2)+.5);
                dst[3]=Byte(255.*covered/(grid*grid)+.5);
            }
        }
    };
    std::thread workers[4];
    for (auto &t:workers) t=std::thread(row);
    for (auto &t:workers) t.join();
    write_png(w,h,pixels);
    return !std::cout;
}
