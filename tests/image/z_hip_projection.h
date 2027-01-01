#pragma once
// W is stored as contiguous rows of K features. For large checkpoint
// projections use one 16x16 workgroup per 128x128 tile. All K dimensions
// on this path are multiples of eight. A partial row group is zero padded.
namespace g9image::z::probe {
#ifdef G9_Z_HOST_TEST
#define Z_PROJ_INLINE inline
#define Z_UNROLL
#else
#define Z_PROJ_INLINE __device__ __forceinline__
#define Z_UNROLL _Pragma("unroll")
#endif
struct Projection128 {
    float left[8][129], right[8][129];
    Z_PROJ_INLINE void load(int x,int y,int r,int c,int t,int m,int n,
                            const float *a,int sa,const float *b,int sb) {
        int lane=16*y+x, index=lane/2, h=(lane%2)*4;
        float av[4]={}, bv[4]={};
        if (r+index<m) __builtin_memcpy(av,a+(r+index)*sa+t+h,sizeof(av));
        if (c+index<n) __builtin_memcpy(bv,b+(c+index)*sb+t+h,sizeof(bv));
        Z_UNROLL
        for (int i=0;i<4;++i) {
            left[h+i][index]=av[i];
            right[h+i][index]=bv[i];
        }
    }
    Z_PROJ_INLINE void accumulate(int x,int y,float (&dots)[8][8]) const {
        Z_UNROLL
        for (int t=0;t<8;++t) {
            float u[8],v[8];
            Z_UNROLL
            for (int j=0;j<8;++j) {
                u[j]=left[t][y+16*j];
                v[j]=right[t][x+16*j];
            }
            Z_UNROLL
            for (int j=0;j<8;++j) {
                Z_UNROLL
                for (int h=0;h<8;++h) dots[j][h]+=u[j]*v[h];
            }
        }
    }
    Z_PROJ_INLINE static void store(int x,int y,int r,int c,int m,int n,
                                    float *out,int sc,const float (&dots)[8][8]) {
        Z_UNROLL
        for (int j=0;j<8;++j) {
            Z_UNROLL
            for (int h=0;h<8;++h) {
                int row=r+y+16*j,col=c+x+16*h;
                if (row<m && col<n) out[row*sc+col]=dots[j][h];
            }
        }
    }
};

#ifndef G9_Z_HOST_TEST
__global__ void project128(int m,int n,int k,const float *a,int sa,const float *b,int sb,
                           float *out,int sc) {
    __shared__ Projection128 tile;
    float dots[8][8]={};
    int x=threadIdx.x,y=threadIdx.y,r=blockIdx.y*128,c=blockIdx.x*128;
    for (int start=0;start<k;start+=8) {
        tile.load(x,y,r,c,start,m,n,a,sa,b,sb);
        __syncthreads();
        tile.accumulate(x,y,dots);
        __syncthreads();
    }
    Projection128::store(x,y,r,c,m,n,out,sc,dots);
}
#endif
#undef Z_PROJ_INLINE
#undef Z_UNROLL
} // namespace g9image::z::probe
