/* Both rotors have inertia. Reuse exactly the same conservative mesh and bearing
 * terms as the prescribed-speed measurement, in a separate translation unit. */
#include "right_angle.c"

enum { MOTOR_TRACE = TRACE + 2 };

/* Velocity Verlet for both angles with exact viscous damping at midstep.
 * A sampled motor command is held for an integer number of full steps. Both
 * half kicks apply that command, including across changes of motor setting. */
int bevel_motor(int na,const double *a,int nb,const double *b,
                int nodes,const double *drive,const double *follower,
                int n,int stride,const double *args,double *trace){
    for(int i=0;i<14;i++)if(!isfinite(args[i]))return -1;
    double dt=args[0],omega=args[1],ramp=args[2],ia=args[3],ib=args[4],drag=args[5],
        alpha=args[6],beta=args[7],drive_shift=args[8],output_shift=args[9],
        torque=args[10],bias=args[11],gain=args[12],cap=args[13];
    if(n<1||n>1000000||dt<=0.||dt>.05||fabs(omega)>.5||fabs(omega)<1.e-9||
        stride<1||stride>n||ramp<0.||ia<=0.||ib<=0.||drag<0.||nodes<8||nodes>1000000||
        fabs(drive_shift)>twopi||fabs(output_shift)>twopi||fabs(alpha)>twopi||
        fabs(beta)>2.*twopi||omega*torque<=0.||bias<0.||gain<0.||cap<0.)return -1;
    System s={0};
    int status=-2;
    if(init(&s,na,a,nb,b))goto end;
    double u=ramp>0.?0.:omega,v=u,decay=exp(-dt*drag/ib),work=0.;
    double ta=0.,tb=0.,command=0.;
    for(int i=0;i<=n;i++,trace+=MOTOR_TRACE){
        const double t=i*dt;
        if(i){
            u+=.5*dt*(ta+command)/ia;
            v+=.5*dt*tb/ib;
            alpha+=dt*u;
            beta+=.5*dt*v;
            const double prev=v;
            v*=decay;
            work+=.5*ib*(prev-v)*(prev+v);
            beta+=.5*dt*v;
        }
        double f[DIM],a0[DIM],b0[DIM];
        if(sample(&s,alpha,beta,f))goto end;
        bearing(nodes,drive,alpha-drive_shift,a0);
        bearing(nodes,follower,beta-output_shift,b0);
        ta=f[4]+a0[5];
        tb=f[5]+b0[5];
        if(i){
            u+=.5*dt*(ta+command)/ia;
            v+=.5*dt*tb/ib;
        }
        const int final=i==n||fabs(beta-alpha)>.45*(twopi/8.)||f[7]<.62;
        if(!final&&i%stride==0){
            double target=t<ramp?t/ramp:1.;
            double relative=bias+gain*(target-u/omega);
            command=torque*fmin(cap,fmax(0.,relative));
        }
        trace[0]=t;trace[1]=alpha;trace[2]=beta;trace[3]=v;trace[4]=work;
        trace[5]=f[0]+a0[0]+b0[0];trace[6]=ta;trace[7]=tb;trace[8]=f[7];
        for(int j=0;j<3;j++){
            trace[9+j]=f[j+1];trace[12+j]=a0[j+1];trace[15+j]=b0[j+1];
        }
        trace[18]=f[0];trace[19]=a0[0];trace[20]=b0[0];
        trace[21]=a0[5];trace[22]=b0[5];trace[23]=f[6];
        trace[24]=u;trace[25]=final?0.:command;
        if(final){
            status=i+1;
            break;
        }
    }
end:
    dispose(&s);
    return status;
}
