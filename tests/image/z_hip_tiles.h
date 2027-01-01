#pragma once

// One workgroup covers a 64x64 output panel. Each of the 256 work items
// computes 16 outputs, preserving the original increasing-K float dot order.
// The host test exercises all the same indexing with sequential tile barriers.
#ifdef G9_Z_HOST_TEST
#define Z_TILE_INLINE inline
#else
#define Z_TILE_INLINE __device__ __forceinline__
#endif

namespace g9image::z::probe {
struct Tile64 {
    float left[16][65],right[16][65];

    Z_TILE_INLINE void load(int x,int y,int r,int c,int start,
                            int m,int n,int k,const float *a,int sa,const float *b,int sb,bool transpose) {
        for (int j=0; j<64; j+=16) {
            int row=r+y+j, column=c+y+j, t=start+x;
            left[x][y+j]=(row<m && t<k) ? a[row*sa+t] : 0;
            if (transpose)
                right[x][y+j]=(column<n && t<k) ? b[column*sb+t] : 0;
            else
                right[y][x+j]=(start+y<k && c+x+j<n) ? b[(start+y)*sb+c+x+j] : 0;
        }
    }
    Z_TILE_INLINE void accumulate(int x,int y,float (&dots)[4][4]) const {
        for (int j=0; j<16; ++j) {
            float l[4],r[4];
            for (int i=0; i<4; ++i) {
                l[i]=left[j][y+16*i];
                r[i]=right[j][x+16*i];
            }
            for (int i=0; i<4; ++i)
                for (int h=0; h<4; ++h) dots[i][h]+=l[i]*r[h];
        }
    }
    Z_TILE_INLINE static void store(int x,int y,int r,int c,int m,int n,
                                    float *out,int sc,float alpha,const float *bias,
                                    const float (&dots)[4][4]) {
        for (int i=0; i<4; ++i) for (int j=0; j<4; ++j) {
            int row=r+y+16*i, col=c+x+16*j;
            if (row<m && col<n)
                out[row*sc+col]=dots[i][j]*alpha+(bias ? bias[col] : 0);
        }
    }
};

#ifndef G9_Z_HOST_TEST
__global__ void wide_product(int m,int n,int k,const float *a,int sa,const float *b,int sb,
                             float *out,int sc,bool transpose,float alpha,const float *bias) {
    __shared__ Tile64 tile;
    float dots[4][4]={};
    int x=threadIdx.x, y=threadIdx.y, r=blockIdx.y*64, c=blockIdx.x*64;
    for (int start=0; start<k; start+=16) {
        tile.load(x,y,r,c,start,m,n,k,a,sa,b,sb,transpose);
        __syncthreads();
        tile.accumulate(x,y,dots);
        __syncthreads();
    }
    Tile64::store(x,y,r,c,m,n,out,sc,alpha,bias,dots);
}
#endif
} // namespace g9image::z::probe
#undef Z_TILE_INLINE
