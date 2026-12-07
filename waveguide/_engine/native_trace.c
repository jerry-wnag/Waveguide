/* Frozen v0.1 ray arithmetic on the already certified real-neighbor graph. */
#include <math.h>
#include <stdint.h>

static double dot(const double *a, const double *b) {
    return (a[0]*b[0] + a[1]*b[1]) + a[2]*b[2];
}
static double norm(const double *a) {
    return sqrt(dot(a,a));
}
static void cross(const double *a,const double *b,double *out) {
    out[0]=a[1]*b[2]-a[2]*b[1];
    out[1]=a[2]*b[0]-a[0]*b[2];
    out[2]=a[0]*b[1]-a[1]*b[0];
}
static void normalize(double *v) {
    double len=norm(v);
    for(int i=0;i<3;i++) v[i]/=len;
}
static int near(double a,double b) {
    return fabs(a-b) <= 2.e-13 * fmax(fmax(fabs(a),fabs(b)),1.e-16);
}
/* Matches the reduction order for the small one-dimensional mass array. */
static double mass_sum(const double *a,int n) {
    if(n<8) {
        double s=-0.;
        for(int i=0;i<n;i++) s+=a[i];
        return s;
    }
    if(n>128) {
        int half=n/2;
        half-=half%8;
        return mass_sum(a,half)+mass_sum(a+half,n-half);
    }
    double r[8];
    for(int j=0;j<8;j++) r[j]=a[j];
    int i=8;
    for(;i<=n-8;i+=8)
        for(int j=0;j<8;j++)r[j]+=a[i+j];
    double s=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]));
    for(;i<n;i++)s+=a[i];
    return s;
}

int trace_native(
    const double *xy, const double *spacing,const double *search,
    const int64_t *offset,const int64_t *edges,
    const double *normal,const uint8_t *planar,
    double cosine,double sine,int width,int maxsteps,
    int64_t seed,const double *dir,double target,double *distance,
    int64_t *anchor,double *centers,int64_t *samples,int64_t *counts,
    int fallback_on_ties
) {
    double v[3] = {dir[0],dir[1],dir[2]};
    double x[3] = {xy[3*seed],xy[3*seed+1],xy[3*seed+2]};
    anchor[0]=seed;
    for(int j=0;j<3;j++) centers[j]=x[j];
    *distance=0.;
    int64_t candidate[width];
    double penalty[width], weights[width];
    for(int time=0;time<maxsteps;time++) {
        int64_t a=anchor[time];
        double pitch=spacing[a], bound=search[a];
        double guess[3];
        for(int m=0;m<3;m++) guess[m]=x[m]+1.3*pitch*v[m];
        int valid=0;
        double best=INFINITY;
        for(int64_t i=offset[a];i<offset[a+1];i++) {
            int64_t b=edges[i];
            int seen=0;
            for(int j=0;j<=time;j++) if(anchor[j]==b) {seen=1;break;}
            if(seen)continue;
            const double *q=xy+3*b;
            double delta[3],residual[3];
            for(int d=0;d<3;d++){delta[d]=q[d]-x[d];residual[d]=q[d]-guess[d];}
            double advance=dot(delta,v), len=norm(delta), error=norm(residual);
            double threshold=cosine*len;
            if(fallback_on_ties && (near(advance,threshold) || near(advance,.12*pitch)
                        || near(error,bound))) return -1;
            if(advance<threshold || advance<=.12*pitch || error>bound)continue;
            candidate[valid]=b;
            double r=error/pitch;
            penalty[valid]=r*r;
            if(penalty[valid]<best)best=penalty[valid];
            valid++;
        }
        if(!valid)return time;
        double center[3]={0.,0.,0.};
        for(int i=0;i<valid;i++) {
            double w=exp(best-penalty[i]);
            weights[i]=w;
            for(int d=0;d<3;d++) center[d]+=w*xy[3*candidate[i]+d];
        }
        double mass=mass_sum(weights,valid);
        for(int d=0;d<3;d++) center[d]/=mass;
        int64_t witness=candidate[0];
        double shortest=INFINITY,second=INFINITY;
        for(int i=0;i<valid;i++){
            const double *point=xy+3*candidate[i];
            double r[3];
            for(int j=0;j<3;j++)r[j]=point[j]-center[j];
            double error=norm(r);
            if(error<shortest){second=shortest;shortest=error;witness=candidate[i];}
            else if(error<second)second=error;
        }
        if(fallback_on_ties && valid>=2 &&
           fabs(second-shortest) <= 1.e-11*pitch) return -1;
        double movement[3];
        for(int j=0;j<3;j++)movement[j]=center[j]-x[j];
        double stride=norm(movement);
        int transport=0;
        double new[3];
        if(planar[a] && planar[witness]) {
            const double *old=normal+3*a;
            const double *next=normal+3*witness;
            double c=dot(old,next), sliding=fabs(dot(v,old));
            if(fallback_on_ties && (near(fabs(c),cosine)||near(sliding,sine)))return -1;
            if(fabs(c)>=cosine && sliding<=sine){
                transport=1;
                for(int d=0;d<3;d++)new[d]=(c<0) ? -next[d] : next[d];
                double k[3], turn[3], term[3];
                cross(old,new,k);
                cross(k,v,turn);
                cross(k,turn,term);
                for(int d=0;d<3;d++)v[d]=(v[d]+turn[d])+term[d]/(1+fabs(c));
                normalize(v);
            }
        }
        if(time>=2){
            double chord[3];
            for(int d=0;d<3;d++)chord[d]=movement[d]/stride;
            if(transport) {
                double along=dot(chord,new);
                for(int d=0;d<3;d++)chord[d]-=along*new[d];
                if(norm(chord)>1.e-12)normalize(chord);
                else for(int d=0;d<3;d++)chord[d]=v[d];
            }
            for(int d=0;d<3;d++)v[d]=.7*v[d]+.3*chord[d];
            normalize(v);
        }
        anchor[time+1]=witness;
        counts[time]=valid;
        for(int i=0;i<valid;i++)samples[time*width+i]=candidate[i];
        for(int d=0;d<3;d++){x[d]=center[d];centers[3*(time+1)+d]=x[d];}
        *distance+=stride;
        if(fallback_on_ties && near(*distance,target))return -1;
        if(*distance>=target)return time+1;
    }
    return maxsteps;
}

int reachable_native(
    int64_t seed, int64_t *allowed, int count, const int64_t *offset,
    const int64_t *edges, uint8_t *unseen,int64_t *stack,int64_t *reached
) {
    for(int i=0;i<count;i++)unseen[allowed[i]]=1;
    unseen[seed]=0;
    stack[0]=seed;
    reached[0]=seed;
    int size=1, total=1;
    while(size>0){
        int64_t p=stack[--size];
        for(int64_t i=offset[p];i<offset[p+1];i++){
            int64_t q=edges[i];
            if(unseen[q]){
                unseen[q]=0;
                stack[size++]=q;
                reached[total++]=q;
            }
        }
    }
    return total;
}

int width_native(const double *xy,const double *local_normal,const uint8_t *planar,
                 double cosine,const double *normal,const int64_t *anchors,
                 const double *centers,const int64_t *offsets,const int64_t *samples,
                 int steps,int max_degree,double *result){
    double reference[3]={0.,0.,0.};
    if(normal)for(int j=0;j<3;j++)reference[j]=normal[j];
    double residual[max_degree];
    int count=0;
    for(int t=0;t<steps;t++){
        const double *center=centers+3*(t+1);
        if(normal){
            int64_t point=anchors[t+1];
            const double *next=local_normal+3*point;
            double c=fabs(dot(next,reference));
            if(planar[point] && near(c,cosine))return -1;
            if(planar[point] && c>=cosine)
                for(int j=0;j<3;j++)reference[j]=next[j];
        }
        if(t<2)continue;
        double tangent[3];
        if(!normal){
            for(int j=0;j<3;j++)tangent[j]=center[j]-centers[3*(t-1)+j];
            normalize(tangent);
        }
        int population=0;
        for(int64_t k=offsets[t];k<offsets[t+1];k++){
            const double *q=xy+3*samples[k];
            double delta[3];
            for(int j=0;j<3;j++)delta[j]=q[j]-center[j];
            double s;
            if(normal)s=fabs(dot(delta,reference));
            else{
                double along=dot(delta,tangent);
                for(int j=0;j<3;j++)delta[j]-=along*tangent[j];
                s=norm(delta);
            }
            int i=population++;
            while(i>0 && residual[i-1]>s){residual[i]=residual[i-1];i--;}
            residual[i]=s;
        }
        if(population){
            double rank=(population-1)*.9;
            int a=(int)rank;
            int b=a+1<population ? a+1 : a;
            double f=rank-a, d=residual[b]-residual[a];
            result[count++]=(f>=.5) ? residual[b]-d*(1-f) : residual[a]+d*f;
        }
    }
    return count;
}
