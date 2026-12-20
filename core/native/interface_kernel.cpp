// Pure C++17 kernel. The C ABI accepts contiguous NumPy arrays through ctypes.
// No Python calls, GIL, NGSolve ABI, or external numerical library in the hot loop.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <thread>
#include <vector>

// Invert the quadratic isoparametric extension in affine physical coordinates.
// The first 16 entries are affine barycentric coefficients. The optional next
// 18 are physical midpoint offsets, in the same edge order as the P2 basis.
static constexpr int tet_edges[6][2] = {{3,0},{3,1},{3,2},{0,1},{0,2},{1,2}};
static void basis(const double* coefficient, const double* x,
                  double* pressure, double* value, double gradient[10][3], bool curved=false) {
    double y[3] = {x[0],x[1],x[2]};
    for (int iteration=0;;++iteration) {
        for (int j=0; j<4; ++j) {
            pressure[j]=coefficient[12+j];
            for (int a=0;a<3;++a) {
                gradient[j][a]=coefficient[4*a+j];
                pressure[j]+=gradient[j][a]*y[a];
            }
            value[j]=pressure[j];
        }
        if (!curved) break;
        double J[3][3]={{1,0,0},{0,1,0},{0,0,1}};
        double residual[3]={y[0]-x[0],y[1]-x[1],y[2]-x[2]};
        for (int k=0;k<6;++k) {
            int i=tet_edges[k][0], j=tet_edges[k][1];
            for (int a=0;a<3;++a) {
                double d=4*coefficient[16+3*k+a];
                residual[a]+=d*pressure[i]*pressure[j];
                for(int b=0;b<3;++b)
                    J[a][b]+=d*(pressure[i]*gradient[j][b]+pressure[j]*gradient[i][b]);
            }
        }
        double adj[3][3];
        for (int a=0;a<3;++a) for(int b=0;b<3;++b)
            adj[a][b]=J[(b+1)%3][(a+1)%3]*J[(b+2)%3][(a+2)%3]
                     -J[(b+1)%3][(a+2)%3]*J[(b+2)%3][(a+1)%3];
        double det=0;
        for(int k=0;k<3;++k) det+=J[0][k]*adj[k][0];
        if (!(det>0) || iteration>=12) {
            // Propagate failure to the checked finite-value scan after the workers join.
            value[0]=std::numeric_limits<double>::quiet_NaN();
            break;
        }
        if (std::max({std::abs(residual[0]),std::abs(residual[1]),std::abs(residual[2])})
            <= 4e-15*(1+std::max({std::abs(x[0]),std::abs(x[1]),std::abs(x[2])}))) {
            for(int j=0;j<4;++j) for(int a=0;a<3;++a) {
                gradient[j][a]=0;
                for(int k=0;k<3;++k) gradient[j][a]+=coefficient[4*k+j]*adj[k][a]/det;
            }
            break;
        }
        for(int a=0;a<3;++a) for(int k=0;k<3;++k) y[a]-=adj[a][k]*residual[k]/det;
    }
    constexpr int edges[6][2] = {{3,0},{3,1},{3,2},{0,1},{0,2},{1,2}};
    for (int k=0; k<6; ++k) {
        int i=edges[k][0], j=edges[k][1];
        value[k+4] = -0.5*pressure[i]*pressure[j];
        for (int a=0; a<3; ++a)
            gradient[k+4][a] = -0.5*(gradient[i][a]*pressure[j]+pressure[i]*gradient[j][a]);
    }
}

#include "interface_patch.hpp"

void fsi_integrate_patch(
    std::int64_t first, std::int64_t last,
    const double* points, const double* weights,
    const std::int64_t* inner, const std::int64_t* outer,
    const double* ci, const double* co,
    const std::int64_t* vi, const std::int64_t* vo,
    const std::int64_t* pi, const std::int64_t* po,
    const double* velocity, const double* center,
    double radius, double viscosity, double penalty_over_h,
    double* matrix, std::int64_t* indices,
    const double* normals, double velocity_skew_sign,bool curved) {
    auto i=inner[first], j=outer[first];
    std::fill(matrix,matrix+68*68,0.0);
    double gram[20][20] = {};
    if (indices) {
        for (int a=0; a<3; ++a)
            for (int k=0; k<10; ++k) {
                indices[a*20+k] = vi[i*30+a*10+k];
                indices[a*20+k+10] = vo[j*30+a*10+k];
            }
        for (int k=0; k<4; ++k) {
            indices[60+k] = pi[i*4+k];
            indices[64+k] = po[j*4+k];
        }
    }
    for (auto q=first; q<last; ++q) {
        double ip[4], op[4], iv[10], ov[10], ig[10][3], og[10][3];
        const double* x=points+3*q;
        basis(ci+(curved?34:16)*i,x,ip,iv,ig,curved);
        basis(co+(curved?34:16)*j,x,op,ov,og,curved);
        double n[3], zin=0, zout=0;
        for (int a=0; a<3; ++a) {
            n[a]=normals ? normals[3*q+a] : (x[a]-center[a])/radius;
            for (int k=0; k<10; ++k) {
                zin += n[a]*iv[k]*velocity[vi[30*i+10*a+k]];
                zout += n[a]*ov[k]*velocity[vo[30*j+10*a+k]];
            }
        }
        double jump[20], average[20], gradient[20][3], gn[20]={}, pressure[8];
        for (int k=0; k<4; ++k) {pressure[k]=0.5*ip[k]; pressure[k+4]=0.5*op[k];}
        for (int k=0; k<10; ++k) {
            jump[k]=iv[k]; jump[k+10]=-ov[k];
            average[k]=0.25*iv[k]*zin; average[k+10]=0.25*ov[k]*zout;
            for (int a=0; a<3; ++a) {
                gradient[k][a]=-0.5*viscosity*ig[k][a];
                gradient[k+10][a]=-0.5*viscosity*og[k][a];
                gn[k]+=gradient[k][a]*n[a]; gn[k+10]+=gradient[k+10][a]*n[a];
            }
        }
        for (int a=0; a<3; ++a) {
            for (int row=0; row<20; ++row) {
                double factor=weights[q]*jump[row];
                for (int p=0; p<8; ++p)
                    matrix[(a*20+row)*68+60+p] += factor*n[a]*pressure[p];
                for (int b=0; b<3; ++b)
                    for (int col=0; col<20; ++col) {
                        double traction=gradient[col][a]*n[b];
                        if (a==b) traction+=gn[col]+average[col];
                        matrix[(a*20+row)*68+b*20+col] += factor*traction;
                    }
            }
        }
        for (int row=0; row<20; ++row)
            for (int col=0; col<20; ++col)
                gram[row][col] += weights[q]*jump[row]*jump[col]*penalty_over_h;
    }
    for (int row=0; row<68; ++row) {
        matrix[row*68+row]=0;
        for (int col=row+1; col<68; ++col) {
            double value=matrix[row*68+col]-matrix[col*68+row];
            if (col<60) value *= velocity_skew_sign;
            matrix[row*68+col]=value; matrix[col*68+row]=-value;
        }
    }
    for (int a=0; a<3; ++a)
        for (int row=0; row<20; ++row)
            for (int col=0; col<20; ++col)
                matrix[(a*20+row)*68+a*20+col] += gram[row][col];
}

extern "C" int fsi_interface_kernel(
    std::int64_t patches, const std::int64_t* offsets,
    const double* points, const double* weights,
    const std::int64_t* inner, const std::int64_t* outer,
    const double* ci, const double* co,
    const std::int64_t* vi, const std::int64_t* vo,
    const std::int64_t* pi, const std::int64_t* po,
    const double* velocity, const double* center,
    double radius, double viscosity, double penalty_over_h,
    int threads, double* matrices, std::int64_t* dofs) {
    if (patches < 0 || radius <= 0 || threads < 1) return 1;
    auto work = [&](std::int64_t begin, std::int64_t end) {
        for (auto patch=begin; patch<end; ++patch)
            fsi_integrate_patch(offsets[patch],offsets[patch+1],points,weights,
                inner,outer,ci,co,vi,vo,pi,po,velocity,center,radius,viscosity,
                penalty_over_h,matrices+patch*68*68,dofs+patch*68);
    };
    int count=std::min<std::int64_t>(threads,patches);
    if (count<=1) work(0,patches);
    else {
        std::vector<std::thread> workers;
        for (int t=0;t<count;++t) workers.emplace_back(work,patches*t/count,patches*(t+1)/count);
        for (auto& worker:workers) worker.join();
    }
    return 0;
}
