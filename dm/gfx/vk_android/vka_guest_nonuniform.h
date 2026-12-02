// NonUniform on a guest's per-vertex indexing of uniform buffer arrays. Plain C, no Vulkan calls (the host test builds it).
// Hagi's GX vertex shaders read the Wii's matrix memory as arrays of uniform buffers (4 position-matrix blocks, 2 normal, 2 dual-texture) and pick the
// block per vertex: a skinned model's vertices name different blocks in one draw. NVIDIA's hardware takes such an index as it comes; Vulkan wants the access
// decorated NonUniform, and Adreno's compilers (Turnip's and Qualcomm's) otherwise read one vertex's block for its whole wave: Mario was stretched across
// the screen while the scenery (one matrix a draw) was right. Each access chain into a Uniform array of Block structs with an index that is not a constant,
// and the chains and loads made from it, are decorated NonUniform, with the capabilities ShaderNonUniform and UniformBufferArrayNonUniformIndexing
// (and SPV_EXT_descriptor_indexing below SPIR-V 1.5). Vulkan 1.2's shaderUniformBufferArrayNonUniformIndexing must be on in the device the module is made on.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { GNU_OP_EXTENSION = 10, GNU_OP_CAPABILITY = 17, GNU_OP_TYPE_ARRAY = 28, GNU_OP_TYPE_RUNTIME_ARRAY = 29, GNU_OP_TYPE_POINTER = 32, GNU_OP_CONSTANT = 43,
       GNU_OP_SPEC_CONSTANT = 50, GNU_OP_VARIABLE = 59, GNU_OP_LOAD = 61, GNU_OP_ACCESS_CHAIN = 65, GNU_OP_IN_BOUNDS_ACCESS_CHAIN = 66, GNU_OP_DECORATE = 71,
       GNU_OP_COPY_OBJECT = 83, GNU_DEC_BLOCK = 2, GNU_DEC_NONUNIFORM = 5300, GNU_CAP_SHADER_NONUNIFORM = 5301, GNU_CAP_UBO_ARRAY_NONUNIFORM = 5306,
       GNU_SC_UNIFORM = 2 };

// The module w (n words) with the decorations added, malloc'd (*out_n words); NULL when it has no such access or is not a module this can read.
// *marked: the ids decorated
static inline uint32_t *guest_spv_nonuniform(const uint32_t *w, size_t n, size_t *out_n, int *marked) {
    *marked = 0; *out_n = 0;
    if (n < 5 || w[0] != 0x07230203u) return NULL;
    uint32_t bound = w[3];
    // 1 constant, 2 Block struct, 3 array of Block, 4 pointer to a Uniform array of Block, 5 such a variable, 6 a non-uniform pointer or value
    uint8_t *kind = calloc(bound ? bound : 1, 1);
    if (!kind) return NULL;
    for (int pass = 0; pass < 2; pass++)   // the decorations come before the types: the Block structs are known on the second pass
        for (size_t i = 5; i < n;) {
            uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
            if (!len || i + len > n) { free(kind); return NULL; }
            const uint32_t *a = w + i;
            if (!pass) { if (op == GNU_OP_DECORATE && len >= 3 && a[2] == GNU_DEC_BLOCK && a[1] < bound) kind[a[1]] = 2; }
            else if ((op == GNU_OP_CONSTANT || op == GNU_OP_SPEC_CONSTANT) && len >= 3 && a[2] < bound) kind[a[2]] = 1;
            else if ((op == GNU_OP_TYPE_ARRAY || op == GNU_OP_TYPE_RUNTIME_ARRAY) && len >= 3 && a[1] < bound && a[2] < bound && kind[a[2]] == 2) kind[a[1]] = 3;
            else if (op == GNU_OP_TYPE_POINTER && len >= 4 && a[1] < bound && a[2] == GNU_SC_UNIFORM && a[3] < bound && kind[a[3]] == 3) kind[a[1]] = 4;
            else if (op == GNU_OP_VARIABLE && len >= 4 && a[1] < bound && a[2] < bound && kind[a[1]] == 4) kind[a[2]] = 5;
            else if ((op == GNU_OP_ACCESS_CHAIN || op == GNU_OP_IN_BOUNDS_ACCESS_CHAIN) && len >= 4 && a[2] < bound && a[3] < bound) {
                if ((kind[a[3]] == 5 && len >= 5 && a[4] < bound && kind[a[4]] != 1) || kind[a[3]] == 6) { kind[a[2]] = 6; (*marked)++; }
            } else if ((op == GNU_OP_LOAD || op == GNU_OP_COPY_OBJECT) && len >= 4 && a[2] < bound && a[3] < bound && kind[a[3]] == 6) { kind[a[2]] = 6; (*marked)++; }
            i += len;
        }
    if (!*marked) { free(kind); return NULL; }
    int has_ext = 0, has_su = 0, has_ubo = 0; size_t cap_end = 5, dec_at = 0;
    for (size_t i = 5; i < n; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == GNU_OP_CAPABILITY && len >= 2) { cap_end = i + len; if (w[i + 1] == GNU_CAP_SHADER_NONUNIFORM) has_su = 1; if (w[i + 1] == GNU_CAP_UBO_ARRAY_NONUNIFORM) has_ubo = 1; }
        if (op == GNU_OP_EXTENSION && len >= 2 && !strncmp((const char *)(w + i + 1), "SPV_EXT_descriptor_indexing", (len - 1) * 4)) has_ext = 1;
        if (!dec_at && op >= 19 && op <= 39) dec_at = i;   // the first type: the decorations go just before it
    }
    if (!dec_at) { free(kind); return NULL; }
    static const char ext[] = "SPV_EXT_descriptor_indexing";   // 27 characters and the NUL: 7 words
    size_t ext_w = w[1] < 0x00010500u && !has_ext ? 1 + (sizeof ext + 3) / 4 : 0;
    size_t add = (size_t)(!has_su + !has_ubo) * 2 + ext_w + (size_t)*marked * 3;
    uint32_t *o = malloc((n + add) * sizeof *o);
    if (!o) { free(kind); return NULL; }
    size_t k = cap_end;
    memcpy(o, w, cap_end * sizeof *o);
    if (!has_su) { o[k++] = 2u << 16 | GNU_OP_CAPABILITY; o[k++] = GNU_CAP_SHADER_NONUNIFORM; }
    if (!has_ubo) { o[k++] = 2u << 16 | GNU_OP_CAPABILITY; o[k++] = GNU_CAP_UBO_ARRAY_NONUNIFORM; }
    if (ext_w) { o[k++] = (uint32_t)ext_w << 16 | GNU_OP_EXTENSION; memset(o + k, 0, (ext_w - 1) * 4); memcpy(o + k, ext, sizeof ext); k += ext_w - 1; }
    memcpy(o + k, w + cap_end, (dec_at - cap_end) * sizeof *o); k += dec_at - cap_end;
    for (uint32_t id = 0; id < bound; id++) if (kind[id] == 6) { o[k++] = 3u << 16 | GNU_OP_DECORATE; o[k++] = id; o[k++] = GNU_DEC_NONUNIFORM; }
    memcpy(o + k, w + dec_at, (n - dec_at) * sizeof *o); k += n - dec_at;
    free(kind);
    *out_n = k; return o;
}
