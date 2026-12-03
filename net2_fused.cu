// One thread handles a spatial location. Each component keeps its own
// sampling grid, with interpolation coefficients reused across channels.
template<int C>
__device__ void sample(const float* x, const float* weights, const float* params,
                       float* out, int h, int w, int index) {
    const int n = h * w;
    const int row = index / w, col = index % w;
    float acc[2][C] = {};
    for (int k = 0; k < 9; ++k) {
        float a = params[(18+k)*n + index];
        float b = params[(45+k)*n + index];
        float sn, cs;
        sincosf(b, &sn, &cs);
        // 2*sigmoid(a+ib). Scale by exp(-abs(a)) to avoid overflow.
        float r = expf(-fabsf(a));
        float re = a >= 0 ? 1.f + r*cs : r + cs;
        float im = a >= 0 ? r*sn : sn;
        float scale = (a >= 0 ? 2.f : 2.f*r) / (re*re + im*im);
        float mask[2] = {scale*re, scale*im};
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            int base = (side*27 + 2*k)*n + index;
            float y = (row - 1 + k/3) + params[base];
            float u = (col - 1 + k%3) + params[base+n];
            if (!(y > -1 && u > -1 && y < h && u < w)) continue;
            int iy = __float2int_rd(y), ix = __float2int_rd(u);
            float dy = y-iy, dx = u-ix;
            float tl = (1-dy)*(1-dx), tr = (1-dy)*dx;
            float bl = dy*(1-dx), br = dy*dx;
            int p = iy*w + ix;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                const float* src = x + (side*C+c)*n;
                float v = tl * ((iy>=0 && ix>=0) ? src[p] : 0.f)
                        + tr * ((iy>=0 && ix+1<w) ? src[p+1] : 0.f)
                        + bl * ((iy+1<h && ix>=0) ? src[p+w] : 0.f)
                        + br * ((iy+1<h && ix+1<w) ? src[p+w+1] : 0.f);
                v *= mask[side];
                #pragma unroll
                for (int o = 0; o < C; ++o)
                    acc[side][o] += v * weights[((side*C+o)*C+c)*9+k];
            }
        }
    }
    #pragma unroll
    for (int side=0; side<2; ++side) {
        #pragma unroll
        for (int o=0; o<C; ++o)
            out[(side*C+o)*n+index] = fmaxf(0.f, acc[side][o]);
    }
}

extern "C" __global__ void fused_dcn(const float* x, const float* weights,
                                     const float* params, float* out, int h, int w, int c) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= h*w) return;
    if (c == 8) sample<8>(x, weights, params, out, h, w, index);
    else sample<1>(x, weights, params, out, h, w, index);
}

// Load the input as native complex pairs. This avoids a full-frame
// deinterleave and writes the activated 16 planar channels directly.
extern "C" __global__ void first_down(const float2* input, const float* weight,
                                      const float* bias, float* out, int h, int w) {
    int p = blockIdx.x*blockDim.x + threadIdx.x;
    if (p >= h*w) return;
    int row = 2*(p/w), col = 2*(p%w);
    float acc[16];
    #pragma unroll
    for (int c=0; c<16; ++c) acc[c] = bias[c];
    #pragma unroll
    for (int k=0; k<9; ++k) {
        int y = row+k/3-1, x = col+k%3-1;
        if (y < 0 || x < 0) continue;
        float2 v = input[y*(2*w)+x];
        #pragma unroll
        for (int c=0; c<16; ++c)
            acc[c] += v.x*weight[c*18+k] + v.y*weight[c*18+9+k];
    }
    #pragma unroll
    for (int c=0; c<16; ++c) out[c*h*w+p] = fmaxf(0.f, acc[c]);
}

// A stride-2, padding-1 transpose convolution with a 4x4 kernel has
// exactly four possible contributors per output pixel and input channel.
template<int Cin, int Cout>
__device__ void upsample(const float* input, const float* weight, const float* bias,
                         int h, int w, int row, int col, float (&values)[Cout]) {
    int y0 = (row-1) >> 1, x0 = (col-1) >> 1;
    int ky = 3 - (row & 1), kx = 3 - (col & 1);
    #pragma unroll
    for (int o=0; o<Cout; ++o) values[o] = bias[o];
    #pragma unroll
    for (int i=0; i<Cin; ++i) {
        #pragma unroll
        for (int y=0; y<2; ++y) {
            #pragma unroll
            for (int x=0; x<2; ++x) {
                if (y0+y<0 || y0+y>=h || x0+x<0 || x0+x>=w) continue;
                float v = input[(i*h+y0+y)*w+x0+x];
                int k = (ky-2*y)*4 + kx-2*x;
                #pragma unroll
                for (int o=0; o<Cout; ++o)
                    values[o] += v * weight[(i*Cout+o)*16+k];
            }
        }
    }
}

extern "C" __global__ void up_skip(const float* input, const float* weight, const float* bias,
                                   float* skip, int h, int w) {
    int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= 4*h*w) return;
    float v[16];
    upsample<2,16>(input, weight, bias, h, w, p/(2*w), p%(2*w), v);
    #pragma unroll
    for (int c=0; c<16; ++c) skip[c*4*h*w+p] += fmaxf(v[c],0.f);
}

extern "C" __global__ void up_phase(const float* input, const float* weight, const float* bias,
                                    float* phase, int h, int w) {
    int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= 4*h*w) return;
    float v[2];
    upsample<16,2>(input, weight, bias, h, w, p/(2*w), p%(2*w), v);
    phase[p] = atan2f(v[1], v[0]);
}
