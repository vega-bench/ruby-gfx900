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
#ifdef G9_Z_PANEL_SUM
// The pinned single-row modulation projection accumulates one leading
// term, fifteen full vectors and a separately reduced 15-term tail.
Z_TILE_INLINE float reduce16(float (&v)[16]) {
    for (int width=8;width; width/=2)
        for (int i=0;i<width;++i) v[i]+=v[i+width];
    return v[0];
}

Z_TILE_INLINE float modulation256(const float *x,const float *w) {
    float v[16]={x[0]*w[0]};
    for (int t=1;t<=240;t+=16)
        for (int j=0;j<16;++j)
            v[j]=__builtin_fmaf(x[t+j],w[t+j],v[j]);
    float tail[16]={reduce16(v)};
    for (int j=0;j<15;++j)
        tail[j]=__builtin_fmaf(x[241+j],w[241+j],tail[j]);
    return reduce16(tail);
}
#endif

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
    template<int begin=0,int end=16>
    Z_TILE_INLINE void accumulate(int x,int y,float (&dots)[4][4]) const {
        for (int j=begin; j<end; ++j) {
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

// Diagnostic only. Mirror panel boundaries observed with the pinned two-thread
// reference. Other inner dimensions keep their serial reduction.
struct TileProduct {
    float dots[4][4]={};
#ifdef G9_Z_PANEL_SUM
    float sum[4][4]={},first[4][4]={};
    Z_TILE_INLINE void finish(int pos,int k) {
        for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
            sum[i][j]+=dots[i][j];
            dots[i][j]=0;
            if (k!=3840 && pos==k/2) {
                first[i][j]=sum[i][j];
                sum[i][j]=0;
            }
            if (pos==k) dots[i][j]=first[i][j]+sum[i][j];
        }
    }
#endif
    Z_TILE_INLINE void step(const Tile64 &tile,int x,int y,int start,int k) {
#ifdef G9_Z_PANEL_SUM
        // For padded attention lengths each quarter ends on an
        // 8-element boundary, sometimes in the middle of a tile.
        bool attention=k>=1056 && k<=1536 && k%32==0;
        int quarter=k/4;
        tile.accumulate<0,8>(x,y,dots);
        if (attention && (start+8==quarter || start+8==3*quarter))
            finish(start+8,k);
        tile.accumulate<8,16>(x,y,dots);
        int pos=start+16;
        if ((attention && (pos==quarter || pos==2*quarter || pos==3*quarter || pos==k)) ||
            (k==3840 && pos%384==0) ||
            (k==10240 && (pos%5120)%384==0))
            finish(pos,k);
#else
        (void)start;
        (void)k;
        tile.accumulate(x,y,dots);
#endif
    }
};

#ifndef G9_Z_HOST_TEST
// Both callers always launch 16 x 16 threads. Allow extra registers for
// the two live partial sums only in the diagnostic configuration.
#ifdef G9_Z_PANEL_SUM
#define G9_Z_PRODUCT_BOUNDS __launch_bounds__(256,1)
#else
#define G9_Z_PRODUCT_BOUNDS
#endif
__global__ G9_Z_PRODUCT_BOUNDS void wide_product(int m,int n,int k,const float *a,int sa,const float *b,int sb,
                             float *out,int sc,bool transpose,float alpha,const float *bias) {
    __shared__ Tile64 tile;
    TileProduct product;
    int x=threadIdx.x, y=threadIdx.y, r=blockIdx.y*64, c=blockIdx.x*64;
    for (int start=0; start<k; start+=16) {
        tile.load(x,y,r,c,start,m,n,k,a,sa,b,sb,transpose);
        __syncthreads();
        product.step(tile,x,y,start,k);
        __syncthreads();
    }
    Tile64::store(x,y,r,c,m,n,out,sc,alpha,bias,product.dots);
}
#endif
} // namespace g9image::z::probe
#undef Z_TILE_INLINE
