#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct Cell {
    int64_t x,y,z;
    bool operator==(const Cell& b) const {return x==b.x && y==b.y && z==b.z;}
};
struct CellHash {
    size_t operator()(const Cell& a) const {
        return (uint64_t(a.x)*0x9e3779b185ebca87ULL) ^
               (uint64_t(a.y)*0xc2b2ae3d27d4eb4fULL) ^
               (uint64_t(a.z)*0x165667b19e3779f9ULL);
    }
};
struct Grid {
    const double* xyz;
    double h;
    std::unordered_map<Cell,std::vector<int64_t>,CellHash> cells;
    Cell cell(const double* p) const {
        return {(int64_t)std::floor(p[0]/h),(int64_t)std::floor(p[1]/h),
                (int64_t)std::floor(p[2]/h)};
    }
};
static double dist2(const double* a,const double* b) {
    double x=a[0]-b[0],y=a[1]-b[1],z=a[2]-b[2];
    return (x*x+y*y)+z*z;
}

extern "C" Grid* grid_make(const double* xyz,int64_t n,double h){
    auto* grid=new Grid{xyz,h,{}};
    grid->cells.reserve(n);
    for(int64_t p=0;p<n;p++)grid->cells[grid->cell(xyz+3*p)].push_back(p);
    return grid;
}
extern "C" void grid_drop(Grid* g){delete g;}
extern "C" void grid_hits(const Grid* g,const double* points,int64_t n,double radius,uint8_t* out){
    const double cutoff=radius*radius;
    for(int64_t i=0;i<n;i++){
        const double* p=points+3*i;
        double lo[3],hi[3];
        for(int d=0;d<3;d++){lo[d]=p[d]-radius;hi[d]=p[d]+radius;}
        auto a=g->cell(lo),b=g->cell(hi);
        out[i]=0;
        for(auto x=a.x;x<=b.x && !out[i];x++)
         for(auto y=a.y;y<=b.y && !out[i];y++)
          for(auto z=a.z;z<=b.z && !out[i];z++){
            auto k=g->cells.find({x,y,z});
            if(k==g->cells.end())continue;
            for(auto j:k->second)if(dist2(p,g->xyz+3*j)<=cutoff){out[i]=1;break;}
          }
    }
}

static std::array<double,3> toward(const double* p,const double* q){
    const double len=std::sqrt(dist2(p,q));
    return {(q[0]-p[0])/len,(q[1]-p[1])/len,(q[2]-p[2])/len};
}
static double triple(const std::array<double,3>& a,const std::array<double,3>& b,
                     const std::array<double,3>& c){
    return a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+
           a[2]*(b[0]*c[1]-b[1]*c[0]);
}
extern "C" int64_t fill_volume(const double* points,int64_t n,const int64_t* offsets,
                             const int64_t* edges,const uint8_t* volume,
                             const int64_t* initial,int64_t count,int64_t* result){
    std::vector<uint8_t> present(n,0),trusted(n,0);
    std::vector<int64_t> queue;
    std::vector<std::array<double,3>> normal;
    int64_t len=0;
    for(int64_t t=0;t<count;t++){
        auto p=initial[t];
        if(present[p])continue;
        present[p]=1;
        result[len++]=p;
        if(volume[p]){trusted[p]=1;queue.push_back(p);}
    }
    for(size_t j=0;j<queue.size();j++){
        auto a=queue[j];
        for(auto k=offsets[a];k<offsets[a+1];k++){
            auto p=edges[k];
            if(present[p]||!volume[p])continue;
            normal.clear();
            for(auto f=offsets[p];f<offsets[p+1];f++){
                auto q=edges[f];
                if(trusted[q])normal.push_back(toward(points+3*p,points+3*q));
            }
            if(normal.size()<4)continue;
            bool solid=false;
            for(size_t i=0;i<normal.size()&&!solid;i++)
             for(size_t h=0;h<i&&!solid;h++)
              for(size_t l=0;l<h&&!solid;l++)
                solid=std::abs(triple(normal[i],normal[h],normal[l]))>=.24;
            if(solid){
                present[p]=trusted[p]=1;
                result[len++]=p;
                queue.push_back(p);
            }
        }
    }
    return len;
}

using Vec = std::array<double,3>;
static Vec read_vector(const double* x){return {x[0],x[1],x[2]};}
static Vec plus(const Vec& a,const Vec& b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
static Vec minus(const Vec& a,const Vec& b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
static Vec scale(const Vec& a,double s){return {s*a[0],s*a[1],s*a[2]};}
static double dot(const Vec& a,const Vec& b){return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];}
static double norm(const Vec& a){return std::sqrt(dot(a,a));}
static Vec normal_unit(const Vec& a){return scale(a,1./norm(a));}
static Vec cross(const Vec& a,const Vec& b){
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
static void put(double* x,const Vec& v){for(int d=0;d<3;++d)x[d]=v[d];}

extern "C" int trace_frame(const double* points,const double* spacing,
                           const int64_t* offsets,const int64_t* edges,
                           const double* normals,const double* tangent,const double* hessian,
                           const uint8_t* planar,const double* width,const double* slack,
                           const double* radii,double cosine,double sine,int edge_count,
                           int limit,int64_t seed,const double* launch,double cap,
                           double* result,int64_t* anchor,double* centers,int64_t* captured,
                           int64_t* counts,double* widths,double* frames) {
    auto p=seed;
    auto x=read_vector(points+3*p);
    auto n=read_vector(normals+3*p);
    auto v=read_vector(launch);
    v=normal_unit(minus(v,scale(n,dot(v,n))));
    anchor[0]=p;
    put(centers,x);
    put(frames,v);
    put(frames+3,cross(n,v));
    put(frames+6,n);
    double length=0.;
    std::vector<double> energy(edge_count);
    int step=0;
    for(;step<limit;step++){
        auto b=cross(n,v);
        auto h=hessian+4*p;
        auto e=tangent+6*p;
        const double u0=(v[0]*e[0]+v[1]*e[2])+v[2]*e[4];
        const double u1=(v[0]*e[1]+v[1]*e[3])+v[2]*e[5];
        const double curvature=u0*(h[0]*u0+h[1]*u1)+u1*(h[2]*u0+h[3]*u1);
        const double pitch=spacing[p],guess=1.3*pitch,radius=radii[p];
        auto candidates=captured+step*edge_count;
        int count=0;
        double cheapest=INFINITY;
        for(auto k=offsets[p];k<offsets[p+1];k++){
            auto q=edges[k];
            if(!planar[q] || std::abs(dot(n,read_vector(normals+3*q)))<cosine)continue;
            auto displacement=minus(read_vector(points+3*q),x);
            auto u=dot(displacement,v), side=dot(displacement,b);
            auto error=std::abs(dot(displacement,n)-.5*curvature*u*u);
            auto error_tangent=(u-guess)*(u-guess)+side*side;
            if(u<=.12*pitch || std::abs(side)>u*sine/cosine ||
               error>slack[p] || error_tangent>radius*radius)continue;
            bool visited=false;
            for(int j=0;j<=step;j++)if(anchor[j]==q){visited=true;break;}
            if(visited)continue;
            candidates[count]=q;
            energy[count]=(error_tangent+error*error)/(pitch*pitch);
            if(energy[count]<cheapest)cheapest=energy[count];
            count++;
        }
        if(!count)break;
        double total=0.;
        Vec new_x={0.,0.,0.};
        for(int j=0;j<count;j++){
            auto w=std::exp(cheapest-energy[j]);
            total+=w;
            new_x=plus(new_x,scale(read_vector(points+3*candidates[j]),w));
        }
        new_x=scale(new_x,1./total);
        int64_t next=candidates[0];
        double best=INFINITY;
        for(int j=0;j<count;j++){
            auto q=candidates[j];
            auto ds=minus(read_vector(points+3*q),new_x);
            auto error=dot(ds,ds);
            if(error<best){best=error;next=q;}
        }
        auto new_n=read_vector(normals+3*next);
        if(dot(n,new_n)<0.)new_n=scale(new_n,-1.);
        auto axis=cross(n,new_n),turn=cross(axis,v);
        v=normal_unit(plus(plus(v,turn),scale(cross(axis,turn),1./(1.+dot(n,new_n)))));
        auto movement=minus(new_x,x);
        length+=norm(movement);
        if(step>=2){
            auto projected=minus(movement,scale(new_n,dot(movement,new_n)));
            if(norm(projected)>1e-12)
                v=normal_unit(plus(scale(v,.7),scale(normal_unit(projected),.3)));
        }
        counts[step]=count;
        widths[step]=width[p];
        p=next;
        x=new_x;
        n=new_n;
        anchor[step+1]=p;
        put(centers+3*(step+1),x);
        put(frames+9*(step+1),v);
        put(frames+9*(step+1)+3,cross(n,v));
        put(frames+9*(step+1)+6,n);
        if(length>=cap){step++;break;}
    }
    *result=length;
    return step;
}
