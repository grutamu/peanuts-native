// PEANUTS: the Android layer for games that render with Vulkan themselves (Super Mario Galaxy and Galaxy 2 on NERD's Hagi, Hades on The Forge), the counterpart
// of dm/gfx/vk/hle_vk.m (Vulkan → Metal) on a host whose GPU speaks Vulkan. The game's code runs natively with the same AAPCS64 ABI and the same struct
// layouts as the phone's driver, so almost every vk* import is a call through the driver with its arguments unchanged: hle_vk_pass.inc, which
// dm/gfx/tools/vk_passthrough_gen.py writes for Vulkan 1.0 and 1.1. This file holds the rest:
//   · instance, physical device and device: the replay's own (vka_dev.c V.inst, V.pd, V.dev), made at start before the game asks; the game's create and
//     destroy calls hand them out and keep them. Its requested extensions and features are logged, not enabled (V.dev has what the replay enabled);
//   · the queue: V.q, which the replay's present thread shares, so every submission, wait and sparse bind holds V.qmu;
//   · the surface (VK_NN_vi_surface) and swapchain: images of this layer's own on V.dev, shown through the replay's present path (vka_present_src) as it
//     shows a generated frame. Layouts: GENERAL while the present reads an image, PRESENT_SRC_KHR while the game has it (a barrier at each acquire and present
//     on the queue, so neither side waits on the CPU);
//   · vkGet*ProcAddr: this layer's own functions by name (the section swvkn), an extension name ending in KHR also tried as the core 1.1 name.
// Every pAllocator is dropped: the driver must not call the game's code from threads of its own.
#if defined(__ANDROID__)
#include "vka.h"
#include "vk_android.h"
#include "../../host/hle.h"
#include <vulkan/vulkan_vi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int mtl_fps_target(void);                 // vka_present.c: 60, or 30 when the frame rate is halved
void mtl_present_wait(uint64_t ticket);   // vka_present.c
void dm_vi_layer_crop(int c[4]);          // hle_vi.c: x, y, w, h the game last cropped its layer to (all 0 = none)
void mtl_set_origin_lower_left(int on);   // vka_exec.c: whether the present turns the picture over (NVN's window origin; 1 until a game says)

#define KLOG(...) LOG("[vkg] " __VA_ARGS__)
#define KRED(...) LOG("[RED] vkg: " __VA_ARGS__)
#define KRED1(...) do { static _Atomic int once_; if (!atomic_exchange(&once_, 1)) KRED(__VA_ARGS__); } while (0)

// VK_REG: registered in the host's import table (swhle) under its own name, and in this layer's own (swvkn) for vkGet*ProcAddr.
// VK_REG_BIG: the same through a stub that runs it on the thread's big host stack (hle_bigstack.c; register arguments only, as HLE_FORCE_BIG)
#define VK_REG(name)                                                                                     \
    PLAT_TABLE(swhle) static const hle_ent hle_vk_##name = {#name, (void *)h_##name};                     \
    PLAT_TABLE(swvkn) static const hle_ent vkn_##name = {#name, (void *)h_##name};
#define VK_REG_BIG(name)                                                                                 \
    extern const char h_##name##_bs[];                                                                   \
    __asm__(".text\n.p2align 2\n.globl " PLAT_ASM_SYM(h_##name##_bs) "\n" PLAT_ASM_HIDDEN " " PLAT_ASM_SYM(h_##name##_bs) "\n" PLAT_ASM_SYM(h_##name##_bs) ":\n" \
            "    adrp x16, " PLAT_ASM_PAGE(h_##name) "\n    add x16, x16, " PLAT_ASM_PAGEOFF(h_##name) "\n    b " PLAT_ASM_SYM(dm_bigstack_enter) "\n"); \
    PLAT_TABLE(swhle) static const hle_ent hle_vk_##name = {#name, (void *)(uintptr_t)h_##name##_bs};    \
    PLAT_TABLE(swvkn) static const hle_ent vkn_##name = {#name, (void *)(uintptr_t)h_##name##_bs};
extern const hle_ent __start_swvkn[] __attribute__((weak)), __stop_swvkn[] __attribute__((weak));

static uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

// A driver entry point the device does not have: the game gets an error (or nothing) instead of a jump to NULL
static int vkp_missing(void) { return VK_ERROR_FEATURE_NOT_PRESENT; }
static PFN_vkVoidFunction vkp_fn(const char *name, int inst) {
    if (!V.dev) vka_init();
    PFN_vkVoidFunction f = inst || !V.dev ? NULL : vk.vkGetDeviceProcAddr(V.dev, name);
    if (!f && V.inst) f = vk.vkGetInstanceProcAddr(V.inst, name);
    if (!f) { KRED("the driver has no %s: the game's calls to it do nothing", name); f = (PFN_vkVoidFunction)vkp_missing; }
    return f;
}

#include "hle_vk_pass.inc"

static VkResult fill_names(const char *const *names, uint32_t n, uint32_t *count, VkExtensionProperties *p) {
    if (!p) { *count = n; return VK_SUCCESS; }
    uint32_t k = umin(*count, n);
    for (uint32_t i = 0; i < k; i++) { memset(&p[i], 0, sizeof p[i]); snprintf(p[i].extensionName, sizeof p[i].extensionName, "%s", names[i]); p[i].specVersion = 1; }
    *count = k; return k < n ? VK_INCOMPLETE : VK_SUCCESS;
}
static void join_names(char *out, size_t n, const char *const *names, uint32_t count) {
    out[0] = 0; size_t o = 0;
    for (uint32_t i = 0; i < count && o + 2 < n; i++) o += (size_t)snprintf(out + o, n - o, "%s%s", i ? " " : "", names[i]);
    if (!count) snprintf(out, n, "none");
}
// What the game is told it can enable: what NVIDIA's Switch driver offers that hle_vk.m found it asks for (the 1.1 ones are core on the phone)
static const char *const g_inst_ext[] = {"VK_KHR_surface", "VK_NN_vi_surface", "VK_KHR_get_physical_device_properties2"};
static const char *const g_dev_ext[] = {"VK_KHR_swapchain", "VK_KHR_descriptor_update_template", "VK_KHR_maintenance1", "VK_KHR_get_memory_requirements2",
                                        "VK_KHR_dedicated_allocation", "VK_KHR_bind_memory2"};

// ---------- Instance and physical device: the replay's ----------
static VkResult h_vkEnumerateInstanceVersion(uint32_t *v) { *v = VK_API_VERSION_1_1; return VK_SUCCESS; }
VK_REG(vkEnumerateInstanceVersion)
static VkResult h_vkEnumerateInstanceLayerProperties(uint32_t *n, VkLayerProperties *p) { (void)p; *n = 0; return VK_SUCCESS; }
VK_REG(vkEnumerateInstanceLayerProperties)
static VkResult h_vkEnumerateInstanceExtensionProperties(const char *layer, uint32_t *n, VkExtensionProperties *p) {
    if (layer) { *n = 0; return VK_ERROR_LAYER_NOT_PRESENT; }
    return fill_names(g_inst_ext, sizeof g_inst_ext / sizeof *g_inst_ext, n, p);
}
VK_REG(vkEnumerateInstanceExtensionProperties)
__attribute__((used)) static VkResult h_vkCreateInstance(const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *a, VkInstance *out) {
    (void)a;
    if (!vka_init() || !V.inst) { KRED("CreateInstance: the replay's Vulkan device is not up"); return VK_ERROR_INITIALIZATION_FAILED; }
    const VkApplicationInfo *ai = ci->pApplicationInfo; char ext[512];
    join_names(ext, sizeof ext, ci->ppEnabledExtensionNames, ci->enabledExtensionCount);
    KLOG("CreateInstance: application %s, engine %s, API %u.%u; extensions %s; %u layers: the replay's instance", ai && ai->pApplicationName ? ai->pApplicationName : "-",
         ai && ai->pEngineName ? ai->pEngineName : "-", ai ? VK_API_VERSION_MAJOR(ai->apiVersion) : 0, ai ? VK_API_VERSION_MINOR(ai->apiVersion) : 0, ext, ci->enabledLayerCount);
    *out = V.inst; return VK_SUCCESS;
}
VK_REG_BIG(vkCreateInstance)
static void h_vkDestroyInstance(VkInstance i, const VkAllocationCallbacks *a) { (void)i; (void)a; }
VK_REG(vkDestroyInstance)
static VkResult h_vkEnumeratePhysicalDevices(VkInstance i, uint32_t *n, VkPhysicalDevice *p) {
    (void)i; if (!p) { *n = 1; return VK_SUCCESS; }
    if (!*n) return VK_INCOMPLETE;
    *n = 1; p[0] = V.pd; return VK_SUCCESS;
}
VK_REG(vkEnumeratePhysicalDevices)
static VkResult h_vkEnumeratePhysicalDeviceGroups(VkInstance i, uint32_t *n, VkPhysicalDeviceGroupProperties *p) {
    (void)i; if (!p) { *n = 1; return VK_SUCCESS; }
    if (!*n) return VK_INCOMPLETE;
    p[0].physicalDeviceCount = 1; p[0].physicalDevices[0] = V.pd; p[0].subsetAllocation = VK_FALSE; *n = 1; return VK_SUCCESS;
}
VK_REG(vkEnumeratePhysicalDeviceGroups)
static VkResult h_vkEnumerateDeviceLayerProperties(VkPhysicalDevice pd, uint32_t *n, VkLayerProperties *p) { (void)pd; (void)p; *n = 0; return VK_SUCCESS; }
VK_REG(vkEnumerateDeviceLayerProperties)
static VkResult h_vkEnumerateDeviceExtensionProperties(VkPhysicalDevice pd, const char *layer, uint32_t *n, VkExtensionProperties *p) {
    (void)pd; if (layer) { *n = 0; return VK_ERROR_LAYER_NOT_PRESENT; }
    return fill_names(g_dev_ext, sizeof g_dev_ext / sizeof *g_dev_ext, n, p);
}
VK_REG(vkEnumerateDeviceExtensionProperties)

// ---------- Device and queue: the replay's ----------
// The features the game asks for that the phone does not have (it gets V.dev either way: the replay enabled what it uses, which covers a Switch game's set)
static void features_check(const VkPhysicalDeviceFeatures *want) {
    if (!want) return;
    VkPhysicalDeviceFeatures have; memset(&have, 0, sizeof have);
    uint64_t fp = vka_fp_host(NULL); h_vkGetPhysicalDeviceFeatures(V.pd, &have); vka_fp_back(fp);
    const VkBool32 *w = (const VkBool32 *)want, *h = (const VkBool32 *)&have; int nw = 0, miss = 0; char lst[256] = "";
    for (size_t i = 0; i < sizeof have / sizeof(VkBool32); i++) if (w[i]) { nw++; if (!h[i]) { miss++; size_t o = strlen(lst); snprintf(lst + o, sizeof lst - o, " #%zu", i); } }
    if (miss) KRED("CreateDevice: %d of the %d features the game asks for are not on this device (VkPhysicalDeviceFeatures members%s)", miss, nw, lst);
    else KLOG("CreateDevice: %d features asked for, all on this device", nw);
}
__attribute__((used)) static VkResult h_vkCreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, const VkAllocationCallbacks *a, VkDevice *out) {
    (void)pd; (void)a;
    if (!vka_init() || !V.dev) { KRED("CreateDevice: the replay's Vulkan device is not up"); return VK_ERROR_INITIALIZATION_FAILED; }
    char ext[512]; join_names(ext, sizeof ext, ci->ppEnabledExtensionNames, ci->enabledExtensionCount);
    uint32_t nq = 0; for (uint32_t i = 0; i < ci->queueCreateInfoCount; i++) nq += ci->pQueueCreateInfos[i].queueCount;
    KLOG("CreateDevice: %u queues; extensions %s: the replay's device (queue family %u)", nq, ext, V.qf);
    const VkPhysicalDeviceFeatures *want = ci->pEnabledFeatures;
    for (const VkBaseInStructure *s = ci->pNext; s && !want; s = s->pNext) if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) want = &((const VkPhysicalDeviceFeatures2 *)s)->features;
    features_check(want);
    *out = V.dev; return VK_SUCCESS;
}
VK_REG_BIG(vkCreateDevice)
static void h_vkDestroyDevice(VkDevice d, const VkAllocationCallbacks *a) { (void)d; (void)a; }
VK_REG(vkDestroyDevice)
static void h_vkGetDeviceQueue(VkDevice d, uint32_t fam, uint32_t idx, VkQueue *q) {
    (void)d; if (fam != V.qf || idx) KRED1("GetDeviceQueue family %u index %u: the one queue (family %u) is given", fam, idx, V.qf);
    *q = V.q;
}
VK_REG(vkGetDeviceQueue)
static void h_vkGetDeviceQueue2(VkDevice d, const VkDeviceQueueInfo2 *qi, VkQueue *q) { h_vkGetDeviceQueue(d, qi->queueFamilyIndex, qi->queueIndex, q); }
VK_REG(vkGetDeviceQueue2)

// The queue is the replay's: its present thread submits on it too (V.qmu)
static PFN_vkQueueSubmit q_submit; static PFN_vkQueueWaitIdle q_idle; static PFN_vkQueueBindSparse q_sparse; static PFN_vkDeviceWaitIdle d_idle;
static void q_fns(void) {
    if (q_submit) return;
    q_idle = (PFN_vkQueueWaitIdle)vkp_fn("vkQueueWaitIdle", 0); q_sparse = (PFN_vkQueueBindSparse)vkp_fn("vkQueueBindSparse", 0);
    d_idle = (PFN_vkDeviceWaitIdle)vkp_fn("vkDeviceWaitIdle", 0);
    __atomic_store_n(&q_submit, (PFN_vkQueueSubmit)vkp_fn("vkQueueSubmit", 0), __ATOMIC_RELEASE);
}
static VkResult q_submit_locked(uint32_t n, const VkSubmitInfo *si, VkFence f) {
    VkResult r = q_submit(V.q, n, si, f);
    if (r == VK_ERROR_DEVICE_LOST) vka_device_lost("the game's vkQueueSubmit");
    return r;
}
__attribute__((used)) static VkResult h_vkQueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence f) {
    (void)q; if (vka_hung()) return VK_ERROR_DEVICE_LOST;
    q_fns(); uint64_t fp = vka_fp_host(NULL);
    pthread_mutex_lock(&V.qmu); VkResult r = q_submit_locked(n, si, f); pthread_mutex_unlock(&V.qmu);
    vka_fp_back(fp);
    if (r) KRED1("vkQueueSubmit %d", r);
    return r;
}
VK_REG_BIG(vkQueueSubmit)
__attribute__((used)) static VkResult h_vkQueueWaitIdle(VkQueue q) {
    (void)q; if (vka_hung()) return VK_ERROR_DEVICE_LOST;
    q_fns(); pthread_mutex_lock(&V.qmu); VkResult r = q_idle(V.q); pthread_mutex_unlock(&V.qmu); return r;
}
VK_REG_BIG(vkQueueWaitIdle)
__attribute__((used)) static VkResult h_vkDeviceWaitIdle(VkDevice d) {
    (void)d; if (vka_hung()) return VK_ERROR_DEVICE_LOST;
    q_fns(); pthread_mutex_lock(&V.qmu); VkResult r = d_idle(V.dev); pthread_mutex_unlock(&V.qmu); return r;
}
VK_REG_BIG(vkDeviceWaitIdle)
__attribute__((used)) static VkResult h_vkQueueBindSparse(VkQueue q, uint32_t n, const VkBindSparseInfo *bi, VkFence f) {
    (void)q; if (vka_hung()) return VK_ERROR_DEVICE_LOST;
    q_fns(); pthread_mutex_lock(&V.qmu); VkResult r = q_sparse(V.q, n, bi, f); pthread_mutex_unlock(&V.qmu); return r;
}
VK_REG_BIG(vkQueueBindSparse)

// ---------- Shader modules: non-uniform indexing ----------
// Hagi's GX vertex shaders read the Wii's matrix memory as arrays of uniform buffers (4 position-matrix blocks, 2 normal, 2 dual-texture) and pick the block per vertex:
// a skinned model's vertices name different blocks in one draw. NVIDIA's hardware takes such an index as it comes; Vulkan wants the access decorated NonUniform, and
// Adreno's compilers (Turnip's and Qualcomm's) otherwise read the block of one vertex for its whole wave: Mario's model was stretched across the screen while the scenery
// (one matrix a draw) was right. Each access chain into a Uniform array of blocks with an index that is not a constant, the chains and loads made from it, are decorated
// NonUniform, with the capabilities (SPV_EXT_descriptor_indexing below SPIR-V 1.5). DM_VKG_NONUNIFORM=0 passes the modules unchanged
enum { OP_EXTENSION = 10, OP_CAPABILITY = 17, OP_TYPE_ARRAY = 28, OP_TYPE_RUNTIME_ARRAY = 29, OP_TYPE_STRUCT = 30, OP_TYPE_POINTER = 32, OP_CONSTANT = 43,
       OP_SPEC_CONSTANT = 50, OP_VARIABLE = 59, OP_LOAD = 61, OP_ACCESS_CHAIN = 65, OP_IN_BOUNDS_ACCESS_CHAIN = 66, OP_DECORATE = 71, OP_COPY_OBJECT = 83,
       DEC_BLOCK = 2, DEC_NONUNIFORM = 5300, CAP_SHADER_NONUNIFORM = 5301, CAP_UBO_ARRAY_NONUNIFORM = 5306, SC_UNIFORM = 2 };
// The module with the decorations added, malloc'd (*out_n words), or NULL when it has no such access (or is not one this can read); *marked: the accesses decorated
static uint32_t *spv_nonuniform(const uint32_t *w, size_t n, size_t *out_n, int *marked) {
    *marked = 0;
    if (n < 5 || w[0] != 0x07230203u) return NULL;
    uint32_t bound = w[3];
    uint8_t *kind = calloc(bound, 1);   // 1 constant, 2 Block struct, 3 array of Block, 4 pointer to Uniform array of Block, 5 such variable, 6 non-uniform pointer / value
    uint32_t *elem = calloc(bound, sizeof *elem);
    if (!kind || !elem) { free(kind); free(elem); return NULL; }
    for (int pass = 0; pass < 2; pass++)   // decorations come before the types, so the Block structs are known on the second pass
        for (size_t i = 5; i < n;) {
            uint32_t op = w[i] & 0xffff, len = w[i] >> 16; if (!len || i + len > n) { free(kind); free(elem); return NULL; }
            const uint32_t *a = w + i;
            if (!pass && op == OP_DECORATE && len >= 3 && a[2] == DEC_BLOCK && a[1] < bound) kind[a[1]] = 2;
            if (pass) {
                if ((op == OP_CONSTANT || op == OP_SPEC_CONSTANT) && len >= 3 && a[2] < bound) kind[a[2]] = 1;
                else if ((op == OP_TYPE_ARRAY || op == OP_TYPE_RUNTIME_ARRAY) && len >= 3 && a[1] < bound && a[2] < bound && kind[a[2]] == 2) kind[a[1]] = 3;
                else if (op == OP_TYPE_POINTER && len >= 4 && a[1] < bound && a[2] == SC_UNIFORM && a[3] < bound && kind[a[3]] == 3) kind[a[1]] = 4;
                else if (op == OP_VARIABLE && len >= 4 && a[2] < bound && a[1] < bound && kind[a[1]] == 4) kind[a[2]] = 5;
                else if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && len >= 4 && a[2] < bound && a[3] < bound) {
                    if ((kind[a[3]] == 5 && len >= 5 && a[4] < bound && kind[a[4]] != 1) || kind[a[3]] == 6) { kind[a[2]] = 6; (*marked)++; }
                } else if ((op == OP_LOAD || op == OP_COPY_OBJECT) && len >= 4 && a[2] < bound && a[3] < bound && kind[a[3]] == 6) { kind[a[2]] = 6; (*marked)++; }
            }
            i += len;
        }
    if (!*marked) { free(kind); free(elem); return NULL; }
    int has_ext = 0, has_cap[2] = {0, 0}; size_t cap_end = 5, dec_at = 0;
    for (size_t i = 5; i < n; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff;
        if (op == OP_CAPABILITY) { cap_end = i + (w[i] >> 16); if (w[i + 1] == CAP_SHADER_NONUNIFORM) has_cap[0] = 1; if (w[i + 1] == CAP_UBO_ARRAY_NONUNIFORM) has_cap[1] = 1; }
        if (op == OP_EXTENSION && !strcmp((const char *)(w + i + 1), "SPV_EXT_descriptor_indexing")) has_ext = 1;
        if (!dec_at && op >= 19 && op <= 39) dec_at = i;   // the first type: the decorations go just before it
    }
    if (!dec_at) { free(kind); free(elem); return NULL; }
    int need_ext = w[1] < 0x00010500 && !has_ext;
    static const char ext[] = "SPV_EXT_descriptor_indexing";   // 27 characters + NUL = 7 words
    size_t ext_w = need_ext ? 1 + (sizeof ext + 3) / 4 : 0, add = (size_t)(!has_cap[0] + !has_cap[1]) * 2 + ext_w + (size_t)*marked * 3;
    uint32_t *o = malloc((n + add) * sizeof *o); if (!o) { free(kind); free(elem); return NULL; }
    size_t k = 0;
    memcpy(o, w, cap_end * sizeof *o); k = cap_end;
    if (!has_cap[0]) { o[k++] = 2u << 16 | OP_CAPABILITY; o[k++] = CAP_SHADER_NONUNIFORM; }
    if (!has_cap[1]) { o[k++] = 2u << 16 | OP_CAPABILITY; o[k++] = CAP_UBO_ARRAY_NONUNIFORM; }
    if (need_ext) { o[k++] = (uint32_t)ext_w << 16 | OP_EXTENSION; memset(o + k, 0, (ext_w - 1) * 4); memcpy(o + k, ext, sizeof ext); k += ext_w - 1; }
    memcpy(o + k, w + cap_end, (dec_at - cap_end) * sizeof *o); k += dec_at - cap_end;
    for (uint32_t id = 0; id < bound; id++) if (kind[id] == 6) { o[k++] = 3u << 16 | OP_DECORATE; o[k++] = id; o[k++] = DEC_NONUNIFORM; }
    memcpy(o + k, w + dec_at, (n - dec_at) * sizeof *o); k += n - dec_at;
    free(kind); free(elem);
    *out_n = k; return o;
}
static PFN_vkCreateShaderModule p_csm;
__attribute__((used)) static VkResult h_vkCreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo *ci, const VkAllocationCallbacks *a, VkShaderModule *out) {
    (void)a; if (!p_csm) p_csm = (PFN_vkCreateShaderModule)vkp_fn("vkCreateShaderModule", 0);
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VKG_NONUNIFORM"); on = !e || atoi(e); }
    size_t nn = 0; int marked = 0;
    uint32_t *patched = on ? spv_nonuniform(ci->pCode, ci->codeSize / 4, &nn, &marked) : NULL;
    VkShaderModuleCreateInfo c2 = *ci; if (patched) { c2.pCode = patched; c2.codeSize = nn * 4; }
    uint64_t fp = vka_fp_host(NULL); VkResult r = p_csm(d, &c2, NULL, out); vka_fp_back(fp);
    static _Atomic int nmod, npatch; int m = atomic_fetch_add(&nmod, 1) + 1, pm = patched ? atomic_fetch_add(&npatch, 1) + 1 : atomic_load(&npatch);
    if (patched && (pm <= 3 || !(pm & (pm - 1)))) KLOG("shader modules: %d of %d so far had non-uniform uniform buffer indexing (this one: %d accesses marked)", pm, m, marked);
    if (r) KRED1("vkCreateShaderModule %d%s", r, patched ? " (a module with NonUniform added)" : "");
    free(patched);
    return r;
}
VK_REG_BIG(vkCreateShaderModule)

// ---------- Pipelines: vertex formats ----------
// GX vertex data arrives in formats NVIDIA's driver fetches and a phone's may not (16- and 8-bit integers read as floats, three-component layouts). Each format a
// pipeline uses is looked up once: one the device cannot fetch is logged with its pipelines' count
static PFN_vkCreateGraphicsPipelines p_gp; static PFN_vkGetPhysicalDeviceFormatProperties p_fmtp;
typedef struct { VkFormat f; int ok; uint32_t uses; } vfmt_seen;
static vfmt_seen g_vf[64]; static int g_nvf; static pthread_mutex_t g_vf_mu = PTHREAD_MUTEX_INITIALIZER;
// The size of one component of a vertex format (the alignment Vulkan asks of its offset and stride); 1 for the packed and 8-bit ones
static uint32_t vfmt_comp(VkFormat f) {
    if (f >= VK_FORMAT_R16_UNORM && f <= VK_FORMAT_R16G16B16A16_SFLOAT) return 2;
    if (f >= VK_FORMAT_R32_UINT && f <= VK_FORMAT_R32G32B32A32_SFLOAT) return 4;
    if (f >= VK_FORMAT_R64_UINT && f <= VK_FORMAT_R64G64B64A64_SFLOAT) return 8;
    return 1;
}
static int vfmt_ok(VkFormat f) {
    pthread_mutex_lock(&g_vf_mu);
    for (int i = 0; i < g_nvf; i++) if (g_vf[i].f == f) { int ok = g_vf[i].ok; if (++g_vf[i].uses == 100 && !ok) KRED("vertex format %d: 100 attributes so far", f); pthread_mutex_unlock(&g_vf_mu); return ok; }
    if (!p_fmtp) p_fmtp = (PFN_vkGetPhysicalDeviceFormatProperties)vkp_fn("vkGetPhysicalDeviceFormatProperties", 1);
    VkFormatProperties fp = {0}; p_fmtp(V.pd, f, &fp);
    int ok = (fp.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0;
    if (g_nvf < 64) g_vf[g_nvf++] = (vfmt_seen){f, ok, 1};
    pthread_mutex_unlock(&g_vf_mu);
    if (ok) KLOG("vertex format %d: fetched by the device", f); else KRED("vertex format %d: the device cannot fetch it", f);
    return ok;
}
__attribute__((used)) static VkResult h_vkCreateGraphicsPipelines(VkDevice d, VkPipelineCache pc, uint32_t n, const VkGraphicsPipelineCreateInfo *ci, const VkAllocationCallbacks *a, VkPipeline *out) {
    (void)a; if (!p_gp) p_gp = (PFN_vkCreateGraphicsPipelines)vkp_fn("vkCreateGraphicsPipelines", 0);
    uint64_t fp = vka_fp_host(NULL);
    for (uint32_t i = 0; i < n; i++) {
        const VkPipelineVertexInputStateCreateInfo *vi = ci[i].pVertexInputState;
        for (uint32_t k = 0; vi && k < vi->vertexAttributeDescriptionCount; k++) {
            const VkVertexInputAttributeDescription *at = &vi->pVertexAttributeDescriptions[k];
            vfmt_ok(at->format);
            uint32_t cs = vfmt_comp(at->format), stride = 0;
            for (uint32_t b = 0; b < vi->vertexBindingDescriptionCount; b++) if (vi->pVertexBindingDescriptions[b].binding == at->binding) stride = vi->pVertexBindingDescriptions[b].stride;
            if (cs > 1 && (at->offset % cs || stride % cs)) {
                static _Atomic int nlog; if (atomic_fetch_add(&nlog, 1) < 40)
                    KRED("misaligned vertex attribute: location %u format %d (components of %u bytes) at offset %u, stride %u", at->location, at->format, cs, at->offset, stride);
            }
        }
        const VkPipelineInputAssemblyStateCreateInfo *ia = ci[i].pInputAssemblyState;
        if (ia) { static _Atomic uint32_t topo; uint32_t bit = 1u << (ia->topology & 31), was = atomic_fetch_or(&topo, bit);
                  if (!(was & bit)) KLOG("topology %d (primitive restart %d)%s", ia->topology, ia->primitiveRestartEnable, ci[i].stageCount > 2 ? ", with a geometry or tessellation stage" : ""); }
    }
    VkResult r = p_gp(d, pc, n, ci, NULL, out);
    vka_fp_back(fp);
    if (r) KRED1("vkCreateGraphicsPipelines %d", r);
    return r;
}
VK_REG_BIG(vkCreateGraphicsPipelines)

static PFN_vkCmdBindVertexBuffers p_bvb; static PFN_vkCmdBindIndexBuffer p_bib;
static void h_vkCmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t n, const VkBuffer *b, const VkDeviceSize *off) {
    if (!p_bvb) p_bvb = (PFN_vkCmdBindVertexBuffers)vkp_fn("vkCmdBindVertexBuffers", 0);
    for (uint32_t i = 0; i < n; i++) if (off[i] & 3) {
        static _Atomic uint32_t seen; uint32_t bit = 1u << (off[i] & 3), was = atomic_fetch_or(&seen, bit);
        static _Atomic int cnt; int c = atomic_fetch_add(&cnt, 1) + 1;
        if (!(was & bit) || !(c & (c - 1))) KRED("vertex buffer %u bound at offset %llu (%llu mod 4; %d such binds)", first + i, (unsigned long long)off[i], (unsigned long long)(off[i] & 3), c);
    }
    p_bvb(cb, first, n, b, off);
}
VK_REG(vkCmdBindVertexBuffers)
static void h_vkCmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkIndexType t) {
    if (!p_bib) p_bib = (PFN_vkCmdBindIndexBuffer)vkp_fn("vkCmdBindIndexBuffer", 0);
    if (off & 3) { static _Atomic int cnt; int c = atomic_fetch_add(&cnt, 1) + 1; if (!(c & (c - 1))) KRED("index buffer (type %d) bound at offset %llu (%d such binds)", t, (unsigned long long)off, c); }
    p_bib(cb, b, off, t);
}
VK_REG(vkCmdBindIndexBuffer)

// ---------- Images ----------
// Each (format, tiling, usage) the game makes an image with is checked once against the device (vkGetPhysicalDeviceImageFormatProperties): one it does not support
// is logged. Hagi's staging images are LINEAR, and NVIDIA samples linear images of formats Adreno does not
static PFN_vkCreateImage p_ci; static PFN_vkGetPhysicalDeviceImageFormatProperties p_ifp;
typedef struct { VkFormat f; VkImageTiling t; VkImageUsageFlags u; VkImageType ty; VkImageCreateFlags fl; } img_key;
static img_key g_ik[128]; static int g_nik; static pthread_mutex_t g_ik_mu = PTHREAD_MUTEX_INITIALIZER;
__attribute__((used)) static VkResult h_vkCreateImage(VkDevice d, const VkImageCreateInfo *ci, const VkAllocationCallbacks *a, VkImage *out) {
    (void)a; if (!p_ci) { p_ci = (PFN_vkCreateImage)vkp_fn("vkCreateImage", 0); p_ifp = (PFN_vkGetPhysicalDeviceImageFormatProperties)vkp_fn("vkGetPhysicalDeviceImageFormatProperties", 1); }
    uint64_t fp = vka_fp_host(NULL);
    img_key k = {ci->format, ci->tiling, ci->usage, ci->imageType, ci->flags}; int fresh = 1;
    pthread_mutex_lock(&g_ik_mu);
    for (int i = 0; i < g_nik; i++) if (!memcmp(&g_ik[i], &k, sizeof k)) { fresh = 0; break; }
    if (fresh && g_nik < 128) g_ik[g_nik++] = k;
    pthread_mutex_unlock(&g_ik_mu);
    if (fresh) {
        VkImageFormatProperties ip; VkResult q = p_ifp(V.pd, ci->format, ci->imageType, ci->tiling, ci->usage, ci->flags, &ip);
        if (q) KRED("image format %d, tiling %d, usage 0x%x, type %d, flags 0x%x (%ux%u): the device does not support it (%d)", ci->format, ci->tiling, ci->usage,
                    ci->imageType, ci->flags, ci->extent.width, ci->extent.height, q);
        else KLOG("image format %d, tiling %d, usage 0x%x, type %d, flags 0x%x: supported", ci->format, ci->tiling, ci->usage, ci->imageType, ci->flags);
    }
    VkResult r = p_ci(d, ci, NULL, out);
    vka_fp_back(fp);
    if (r) KRED1("vkCreateImage %d", r);
    return r;
}
VK_REG_BIG(vkCreateImage)

// ---------- Transfers inside a render pass ----------
// Hagi copies from its EFB with vkCmdCopyImage (and puts barriers) between vkCmdBeginRenderPass and vkCmdEndRenderPass, which Vulkan does not allow and NVIDIA's
// driver runs. On a tiler the pass's attachments live in tile memory until it ends, so such a copy reads stale memory (the Comet Observatory came out black).
// As hle_vk.m does on Metal: a transfer or barrier inside a pass suspends it (ends it, the attachments stored), runs as recorded, and the next command that needs the
// pass resumes it with a variant whose attachments load what was stored. A render pass that has been suspended once begins from then on as a variant that stores every
// attachment (its own store ops would drop a depth buffer the rest of the pass still tests against); until then its first suspension can lose what its store ops drop.
// The recording thread's open pass is the command buffer's (a command buffer is recorded on one thread at a time). Single-subpass passes only. DM_VKG_RP_SPLIT=0: off
typedef struct {
    VkRenderPass rp, store, resume;   // the game's; every attachment stored; every attachment loaded (initial layout: the store variant's final), the game's store ops and final layouts
    uint32_t natt, nsub; VkAttachmentDescription att[8]; VkRenderPassCreateInfo ci; VkSubpassDescription sub; VkAttachmentReference refs[10];
    _Atomic int splits;
} rp_info;
#define NRP 512
static rp_info *g_rp[NRP]; static pthread_mutex_t g_rp_mu = PTHREAD_MUTEX_INITIALIZER;
static unsigned rp_slot(VkRenderPass rp) { uint64_t h = (uint64_t)(uintptr_t)rp; h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; return (unsigned)(h >> 40) % NRP; }
static rp_info *rp_find(VkRenderPass rp) {
    for (unsigned i = rp_slot(rp), n = 0; n < NRP; i = (i + 1) % NRP, n++) { rp_info *r = __atomic_load_n(&g_rp[i], __ATOMIC_ACQUIRE); if (!r) return NULL; if (r->rp == rp) return r; }
    return NULL;
}
static int g_split_on = -1;
#define PASS(name) static PFN_##name q_##name; if (!q_##name) q_##name = (PFN_##name)vkp_fn(#name, 0)
__attribute__((used)) static VkResult h_vkCreateRenderPass(VkDevice d, const VkRenderPassCreateInfo *ci, const VkAllocationCallbacks *a, VkRenderPass *out) {
    (void)a; PASS(vkCreateRenderPass);
    uint64_t fp = vka_fp_host(NULL); VkResult r = q_vkCreateRenderPass(d, ci, NULL, out); vka_fp_back(fp);
    if (r || ci->attachmentCount > 8 || ci->subpassCount != 1) { if (!r && ci->subpassCount != 1) KRED1("a render pass with %u subpasses: not split around transfers", ci->subpassCount); return r; }
    const VkSubpassDescription *s = ci->pSubpasses;
    uint32_t nref = s->colorAttachmentCount + (s->pDepthStencilAttachment ? 1 : 0);
    if (s->inputAttachmentCount || s->pResolveAttachments || nref > 10) return r;
    rp_info *ri = calloc(1, sizeof *ri); if (!ri) return r;
    ri->rp = *out; ri->natt = ci->attachmentCount; ri->nsub = 1; memcpy(ri->att, ci->pAttachments, ci->attachmentCount * sizeof *ri->att);
    memcpy(ri->refs, s->pColorAttachments, s->colorAttachmentCount * sizeof *ri->refs); if (s->pDepthStencilAttachment) ri->refs[s->colorAttachmentCount] = *s->pDepthStencilAttachment;
    ri->sub = *s; ri->sub.pColorAttachments = ri->refs; ri->sub.pDepthStencilAttachment = s->pDepthStencilAttachment ? &ri->refs[s->colorAttachmentCount] : NULL;
    ri->ci = *ci; ri->ci.pNext = NULL; ri->ci.pAttachments = ri->att; ri->ci.pSubpasses = &ri->sub; ri->ci.dependencyCount = 0; ri->ci.pDependencies = NULL;
    pthread_mutex_lock(&g_rp_mu);
    for (unsigned i = rp_slot(*out), n = 0; n < NRP; i = (i + 1) % NRP, n++) if (!g_rp[i]) { __atomic_store_n(&g_rp[i], ri, __ATOMIC_RELEASE); ri = NULL; break; }
    pthread_mutex_unlock(&g_rp_mu);
    if (ri) { KRED1("more than %d render passes: the rest are not split around transfers", NRP); free(ri); }
    return r;
}
VK_REG_BIG(vkCreateRenderPass)
static void h_vkDestroyRenderPass(VkDevice d, VkRenderPass rp, const VkAllocationCallbacks *a) { (void)a; PASS(vkDestroyRenderPass); q_vkDestroyRenderPass(d, rp, NULL); }   // its info and variants are kept (a handle can come back: the info is replaced then)
VK_REG(vkDestroyRenderPass)
// The variants, made at the first suspension (under g_rp_mu)
static int rp_variants(rp_info *ri) {
    if (ri->resume) return 1;
    PASS(vkCreateRenderPass);
    VkAttachmentDescription st[8], re[8];
    for (uint32_t i = 0; i < ri->natt; i++) {
        st[i] = ri->att[i]; st[i].storeOp = st[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        re[i] = ri->att[i]; re[i].loadOp = re[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD; re[i].initialLayout = st[i].finalLayout;
        if (re[i].initialLayout == VK_IMAGE_LAYOUT_UNDEFINED) re[i].initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    VkRenderPassCreateInfo c1 = ri->ci, c2 = ri->ci; c1.pAttachments = st; c2.pAttachments = re;
    uint64_t fp = vka_fp_host(NULL);
    VkResult r = q_vkCreateRenderPass(V.dev, &c1, NULL, &ri->store); if (!r) r = q_vkCreateRenderPass(V.dev, &c2, NULL, &ri->resume);
    vka_fp_back(fp);
    if (r) { KRED("render pass variants: %d", r); ri->store = ri->resume = VK_NULL_HANDLE; return 0; }
    return 1;
}
// The recording thread's open pass: its command buffer, its begin info, its info, and whether it is suspended
static __thread VkCommandBuffer t_rp_cb; static __thread VkRenderPassBeginInfo t_bi; static __thread rp_info *t_ri; static __thread int t_susp; static __thread VkSubpassContents t_sc;
static _Atomic uint64_t g_nsusp;
static void h_vkCmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, VkSubpassContents sc) {
    PASS(vkCmdBeginRenderPass);
    if (g_split_on < 0) { const char *e = getenv("DM_VKG_RP_SPLIT"); g_split_on = !e || atoi(e); }
    t_rp_cb = cb; t_bi = *bi; t_bi.pNext = NULL; t_susp = 0; t_sc = sc; t_ri = g_split_on ? rp_find(bi->renderPass) : NULL;
    VkRenderPassBeginInfo b2 = *bi;
    if (t_ri && atomic_load_explicit(&t_ri->splits, memory_order_relaxed) && t_ri->store) b2.renderPass = t_ri->store;
    q_vkCmdBeginRenderPass(cb, &b2, sc);
}
VK_REG(vkCmdBeginRenderPass)
static const VkMemoryBarrier g_full = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
// A transfer or barrier is about to be recorded on cb: suspend its open pass
static void rp_suspend(VkCommandBuffer cb) {
    if (t_rp_cb != cb || t_susp || !t_ri) return;
    PASS(vkCmdEndRenderPass); PASS(vkCmdPipelineBarrier);
    if (!atomic_fetch_add(&t_ri->splits, 1)) { pthread_mutex_lock(&g_rp_mu); int ok = rp_variants(t_ri); pthread_mutex_unlock(&g_rp_mu); if (!ok) return; }
    if (!t_ri->resume) return;
    q_vkCmdEndRenderPass(cb);
    q_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &g_full, 0, NULL, 0, NULL);   // the stored attachments, then the transfer
    t_susp = 1;
    uint64_t n = atomic_fetch_add(&g_nsusp, 1) + 1; if (n <= 2 || !(n & (n - 1))) KLOG("render pass suspended around a transfer or barrier (%llu so far)", (unsigned long long)n);
}
// A command that needs the pass: resume it with the attachments loaded
static void rp_resume(VkCommandBuffer cb) {
    if (t_rp_cb != cb || !t_susp) return;
    PASS(vkCmdBeginRenderPass); PASS(vkCmdPipelineBarrier);
    q_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &g_full, 0, NULL, 0, NULL);   // the transfers, then the pass's loads
    VkRenderPassBeginInfo b2 = t_bi; b2.renderPass = t_ri->resume; b2.clearValueCount = 0; b2.pClearValues = NULL;
    q_vkCmdBeginRenderPass(cb, &b2, t_sc);
    t_susp = 0;
}
static void h_vkCmdEndRenderPass(VkCommandBuffer cb) {
    PASS(vkCmdEndRenderPass);
    if (t_rp_cb == cb) { rp_resume(cb); t_rp_cb = VK_NULL_HANDLE; t_ri = NULL; }   // a suspended pass ends as itself: its final layouts and store ops
    q_vkCmdEndRenderPass(cb);
}
VK_REG(vkCmdEndRenderPass)
#define INRP(cb) do { if (t_rp_cb == (cb)) rp_suspend(cb); } while (0)
#define NEEDRP(cb) do { if (t_rp_cb == (cb) && t_susp) rp_resume(cb); } while (0)
static void h_vkCmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageCopy *r) { PASS(vkCmdCopyImage); INRP(cb); q_vkCmdCopyImage(cb, s, sl, d, dl, n, r); }
VK_REG(vkCmdCopyImage)
static void h_vkCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t n, const VkBufferImageCopy *r) { PASS(vkCmdCopyBufferToImage); INRP(cb); q_vkCmdCopyBufferToImage(cb, s, d, dl, n, r); }
VK_REG(vkCmdCopyBufferToImage)
static void h_vkCmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t n, const VkBufferImageCopy *r) { PASS(vkCmdCopyImageToBuffer); INRP(cb); q_vkCmdCopyImageToBuffer(cb, s, sl, d, n, r); }
VK_REG(vkCmdCopyImageToBuffer)
static void h_vkCmdBlitImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageBlit *r, VkFilter f) { PASS(vkCmdBlitImage); INRP(cb); q_vkCmdBlitImage(cb, s, sl, d, dl, n, r, f); }
VK_REG(vkCmdBlitImage)
static void h_vkCmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageResolve *r) { PASS(vkCmdResolveImage); INRP(cb); q_vkCmdResolveImage(cb, s, sl, d, dl, n, r); }
VK_REG(vkCmdResolveImage)
static void h_vkCmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t n, const VkBufferCopy *r) { PASS(vkCmdCopyBuffer); INRP(cb); q_vkCmdCopyBuffer(cb, s, d, n, r); }
VK_REG(vkCmdCopyBuffer)
static void h_vkCmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize n, const void *p) { PASS(vkCmdUpdateBuffer); INRP(cb); q_vkCmdUpdateBuffer(cb, b, o, n, p); }
VK_REG(vkCmdUpdateBuffer)
static void h_vkCmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize n, uint32_t v) { PASS(vkCmdFillBuffer); INRP(cb); q_vkCmdFillBuffer(cb, b, o, n, v); }
VK_REG(vkCmdFillBuffer)
static void h_vkCmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue *v, uint32_t n, const VkImageSubresourceRange *r) { PASS(vkCmdClearColorImage); INRP(cb); q_vkCmdClearColorImage(cb, i, l, v, n, r); }
VK_REG(vkCmdClearColorImage)
static void h_vkCmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearDepthStencilValue *v, uint32_t n, const VkImageSubresourceRange *r) { PASS(vkCmdClearDepthStencilImage); INRP(cb); q_vkCmdClearDepthStencilImage(cb, i, l, v, n, r); }
VK_REG(vkCmdClearDepthStencilImage)
static void h_vkCmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags df, uint32_t nm, const VkMemoryBarrier *m,
                                   uint32_t nb, const VkBufferMemoryBarrier *b, uint32_t ni, const VkImageMemoryBarrier *im) {
    PASS(vkCmdPipelineBarrier); INRP(cb); q_vkCmdPipelineBarrier(cb, ss, ds, df, nm, m, nb, b, ni, im);
}
VK_REG(vkCmdPipelineBarrier)
static void h_vkCmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) { PASS(vkCmdDraw); NEEDRP(cb); q_vkCmdDraw(cb, vc, ic, fv, fi); }
VK_REG(vkCmdDraw)
static void h_vkCmdDrawIndexed(VkCommandBuffer cb, uint32_t n, uint32_t ic, uint32_t fi, int32_t vo, uint32_t fin) { PASS(vkCmdDrawIndexed); NEEDRP(cb); q_vkCmdDrawIndexed(cb, n, ic, fi, vo, fin); }
VK_REG(vkCmdDrawIndexed)
static void h_vkCmdDrawIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s) { PASS(vkCmdDrawIndirect); NEEDRP(cb); q_vkCmdDrawIndirect(cb, b, o, n, s); }
VK_REG(vkCmdDrawIndirect)
static void h_vkCmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s) { PASS(vkCmdDrawIndexedIndirect); NEEDRP(cb); q_vkCmdDrawIndexedIndirect(cb, b, o, n, s); }
VK_REG(vkCmdDrawIndexedIndirect)
static void h_vkCmdClearAttachments(VkCommandBuffer cb, uint32_t na, const VkClearAttachment *a, uint32_t nr, const VkClearRect *r) { PASS(vkCmdClearAttachments); NEEDRP(cb); q_vkCmdClearAttachments(cb, na, a, nr, r); }
VK_REG(vkCmdClearAttachments)
static void h_vkCmdNextSubpass(VkCommandBuffer cb, VkSubpassContents sc) { PASS(vkCmdNextSubpass); NEEDRP(cb); q_vkCmdNextSubpass(cb, sc); }
VK_REG(vkCmdNextSubpass)
static void h_vkCmdExecuteCommands(VkCommandBuffer cb, uint32_t n, const VkCommandBuffer *s) { PASS(vkCmdExecuteCommands); NEEDRP(cb); q_vkCmdExecuteCommands(cb, n, s); }
VK_REG(vkCmdExecuteCommands)
#undef INRP
#undef NEEDRP
#undef PASS

// ---------- Surface (VK_NN_vi_surface): the replay's window ----------
typedef struct { void *win; } vkg_surf;
static VkExtent2D surf_ext(void) { return dm_opmode() ? (VkExtent2D){1920, 1080} : (VkExtent2D){1280, 720}; }
static VkResult h_vkCreateViSurfaceNN(VkInstance i, const VkViSurfaceCreateInfoNN *ci, const VkAllocationCallbacks *a, VkSurfaceKHR *out) {
    (void)i; (void)a; vkg_surf *s = calloc(1, sizeof *s); if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->win = ci->window; *out = (VkSurfaceKHR)(uintptr_t)s;
    KLOG("CreateViSurfaceNN window %p", ci->window); return VK_SUCCESS;
}
VK_REG(vkCreateViSurfaceNN)
static void h_vkDestroySurfaceKHR(VkInstance i, VkSurfaceKHR s, const VkAllocationCallbacks *a) { (void)i; (void)a; free((void *)(uintptr_t)s); }
VK_REG(vkDestroySurfaceKHR)
static VkResult h_vkGetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice pd, uint32_t fam, VkSurfaceKHR s, VkBool32 *ok) { (void)pd; (void)s; *ok = fam == V.qf; return VK_SUCCESS; }
VK_REG(vkGetPhysicalDeviceSurfaceSupportKHR)
static VkResult h_vkGetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice pd, VkSurfaceKHR s, VkSurfaceCapabilitiesKHR *c) {
    (void)pd; (void)s; memset(c, 0, sizeof *c);
    c->minImageCount = 2; c->maxImageCount = 4; c->currentExtent = surf_ext(); c->minImageExtent = (VkExtent2D){1, 1}; c->maxImageExtent = (VkExtent2D){1920, 1080};
    // INHERIT as well: Super Mario Galaxy creates its swapchain with preTransform INHERIT and asserts when the surface does not list it (main+0x4d26e0)
    c->maxImageArrayLayers = 1; c->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR; c->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    c->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR | VK_SURFACE_TRANSFORM_INHERIT_BIT_KHR;
    c->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    return VK_SUCCESS;
}
VK_REG(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)
static VkResult h_vkGetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice pd, VkSurfaceKHR s, uint32_t *n, VkSurfaceFormatKHR *f) {
    (void)pd; (void)s;
    static const VkSurfaceFormatKHR fs[] = {{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
                                            {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}};
    const uint32_t k = sizeof fs / sizeof *fs;
    if (!f) { *n = k; return VK_SUCCESS; }
    uint32_t m = umin(*n, k); memcpy(f, fs, m * sizeof *fs); *n = m; return m < k ? VK_INCOMPLETE : VK_SUCCESS;
}
VK_REG(vkGetPhysicalDeviceSurfaceFormatsKHR)
static VkResult h_vkGetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice pd, VkSurfaceKHR s, uint32_t *n, VkPresentModeKHR *m) {
    (void)pd; (void)s; if (!m) { *n = 1; return VK_SUCCESS; }
    if (!*n) return VK_INCOMPLETE;
    *n = 1; m[0] = VK_PRESENT_MODE_FIFO_KHR; return VK_SUCCESS;
}
VK_REG(vkGetPhysicalDeviceSurfacePresentModesKHR)

// ---------- Swapchain: images of this layer's own, shown by the replay's present ----------
#define NSC 4
typedef struct {
    uint32_t n, next, w, h; VkFormat fmt;
    vka_img *im[NSC];
    VkCommandBuffer acq[NSC], pres[NSC];   // GENERAL → PRESENT_SRC_KHR when the game acquires it, back when it presents it
    uint64_t ticket[NSC];                  // its last present (mtl_present_wait)
} vkg_swap;
static VkCommandPool g_pool;   // the swapchains' barrier command buffers, recorded once at creation
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;

static int fmt_srgb(VkFormat f) { return f == VK_FORMAT_B8G8R8A8_SRGB || f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_A8B8G8R8_SRGB_PACK32; }
static VkFormat fmt_unorm(VkFormat f) {
    switch (f) {
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default: return f;
    }
}
// One swapchain image as a vka_img the present can show and hold (as vka_framegen.c out_new): its own image and memory, which vka_tex_drop's last reference destroys
static vka_img *sc_image(VkExtent2D e, VkFormat fmt, VkImageUsageFlags usage, uint32_t i) {
    vka_img *im = calloc(1, sizeof *im);
    if (!im) return NULL;
    im->serial = 0xF7000000ull + i; im->refs = 1; im->inited = 1; im->gpu_owned = 1;
    // stored as the UNORM twin: the present moves raw bytes (vka_present.c raw_unorm_twin); MUTABLE_FORMAT lets the game's sRGB views and the present's UNORM ones coexist
    im->f = (vka_fmt){fmt, fmt, 0, (uint8_t)fmt_srgb(fmt), 4, 1, 1};
    im->d.target = NVN_TEXTURE_TARGET_2D; im->d.width = e.width; im->d.height = e.height;
    im->usage = usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    im->aspect = VK_IMAGE_ASPECT_COLOR_BIT; im->w = e.width; im->h = e.height; im->depth = im->layers = im->levels = im->samples = 1;
    im->cflags = fmt_srgb(fmt) || fmt_unorm(fmt) != fmt ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = im->cflags, .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {e.width, e.height, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = im->usage};
    VkResult r = vk.vkCreateImage(V.dev, &ci, NULL, &im->img);
    VkMemoryRequirements mr = {0}; if (!r) vk.vkGetImageMemoryRequirements(V.dev, im->img, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (!r && ai.memoryTypeIndex == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &im->m.dm);
    if (!r) r = vk.vkBindImageMemory(V.dev, im->img, im->m.dm, 0);
    if (r) { KRED("swapchain image %u (%ux%u format %d): %d", i, e.width, e.height, fmt, r); vka_tex_drop(im); return NULL; }
    return im;
}
static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, .oldLayout = from, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
}
static VkCommandBuffer cb_new(void) {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (!g_pool) { VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = V.qf}; if (vk.vkCreateCommandPool(V.dev, &pi, NULL, &g_pool)) return cb; }
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    if (vk.vkAllocateCommandBuffers(V.dev, &ai, &cb)) return VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT};
    vk.vkBeginCommandBuffer(cb, &bi);
    return cb;
}
static VkCommandBuffer cb_barrier(VkImage img, VkImageLayout from, VkImageLayout to) {
    VkCommandBuffer cb = cb_new(); if (!cb) return cb;
    barrier(cb, img, from, to); vk.vkEndCommandBuffer(cb); return cb;
}
static void sc_free(vkg_swap *sc) {
    pthread_mutex_lock(&g_pool_mu);
    for (uint32_t i = 0; i < sc->n; i++) {
        if (sc->acq[i]) h_vkFreeCommandBuffers(V.dev, g_pool, 1, &sc->acq[i]);
        if (sc->pres[i]) h_vkFreeCommandBuffers(V.dev, g_pool, 1, &sc->pres[i]);
        if (sc->im[i]) vka_tex_drop(sc->im[i]);   // the last reference unless the present still holds it (it drops its own)
    }
    pthread_mutex_unlock(&g_pool_mu);
    free(sc);
}
__attribute__((used)) static VkResult h_vkCreateSwapchainKHR(VkDevice d, const VkSwapchainCreateInfoKHR *ci, const VkAllocationCallbacks *a, VkSwapchainKHR *out) {
    (void)d; (void)a; q_fns();
    vkg_swap *sc = calloc(1, sizeof *sc); if (!sc) return VK_ERROR_OUT_OF_HOST_MEMORY;
    sc->n = umin(umax(ci->minImageCount, 2), NSC); sc->w = ci->imageExtent.width; sc->h = ci->imageExtent.height; sc->fmt = ci->imageFormat;
    uint64_t fp = vka_fp_host(NULL); VkResult r = VK_SUCCESS;
    pthread_mutex_lock(&g_pool_mu);
    VkCommandBuffer init = cb_new();   // every image starts in GENERAL, as after a present
    for (uint32_t i = 0; i < sc->n && !r; i++) {
        sc->im[i] = sc_image(ci->imageExtent, ci->imageFormat, ci->imageUsage, i);
        if (!sc->im[i]) { r = VK_ERROR_OUT_OF_DEVICE_MEMORY; break; }
        VkImage img = sc->im[i]->img;
        if (init) barrier(init, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        sc->acq[i] = cb_barrier(img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        sc->pres[i] = cb_barrier(img, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_GENERAL);
        if (!sc->acq[i] || !sc->pres[i]) r = VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    if (init) {
        vk.vkEndCommandBuffer(init);
        if (!r) { VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &init};
                  pthread_mutex_lock(&V.qmu); r = q_submit_locked(1, &si, VK_NULL_HANDLE); if (!r) r = q_idle(V.q); pthread_mutex_unlock(&V.qmu); }
        h_vkFreeCommandBuffers(V.dev, g_pool, 1, &init);
    } else r = VK_ERROR_OUT_OF_HOST_MEMORY;
    pthread_mutex_unlock(&g_pool_mu);
    vka_fp_back(fp);
    if (r) { KRED("CreateSwapchainKHR %ux%u format %d: %d", sc->w, sc->h, sc->fmt, r); sc_free(sc); return r; }
    mtl_set_origin_lower_left(0);   // a Vulkan image's first row is its top: the present must not turn it over as it does NVN's lower-left window textures
    KLOG("swapchain %ux%u format %d, %u images (at least %u asked for), present mode %d, transform 0x%x, usage 0x%x", sc->w, sc->h, sc->fmt, sc->n, ci->minImageCount,
         ci->presentMode, ci->preTransform, ci->imageUsage);
    *out = (VkSwapchainKHR)(uintptr_t)sc; return VK_SUCCESS;
}
VK_REG_BIG(vkCreateSwapchainKHR)
__attribute__((used)) static void h_vkDestroySwapchainKHR(VkDevice d, VkSwapchainKHR h, const VkAllocationCallbacks *a) {
    (void)d; (void)a; vkg_swap *sc = (vkg_swap *)(uintptr_t)h; if (!sc) return;
    for (uint32_t i = 0; i < sc->n; i++) if (sc->ticket[i]) mtl_present_wait(sc->ticket[i]);
    q_fns(); uint64_t fp = vka_fp_host(NULL);
    pthread_mutex_lock(&V.qmu); q_idle(V.q); pthread_mutex_unlock(&V.qmu);
    sc_free(sc); vka_fp_back(fp);
}
VK_REG_BIG(vkDestroySwapchainKHR)
static VkResult h_vkGetSwapchainImagesKHR(VkDevice d, VkSwapchainKHR h, uint32_t *n, VkImage *out) {
    (void)d; vkg_swap *sc = (vkg_swap *)(uintptr_t)h;
    if (!out) { *n = sc->n; return VK_SUCCESS; }
    uint32_t k = umin(*n, sc->n); for (uint32_t i = 0; i < k; i++) out[i] = sc->im[i]->img;
    *n = k; return k < sc->n ? VK_INCOMPLETE : VK_SUCCESS;
}
VK_REG(vkGetSwapchainImagesKHR)
// The image whose present is oldest: its last present has been handed to the GPU (mtl_present_wait), and the barrier submitted after that copy on the same queue
// makes the game's drawing wait for it. Pacing: the present queue's own back-pressure (vka_present_reserve) and FIFO
__attribute__((used)) static VkResult h_vkAcquireNextImageKHR(VkDevice d, VkSwapchainKHR h, uint64_t timeout, VkSemaphore sem, VkFence f, uint32_t *idx) {
    (void)d; (void)timeout; vkg_swap *sc = (vkg_swap *)(uintptr_t)h;
    if (vka_hung()) return VK_ERROR_DEVICE_LOST;
    uint32_t i = sc->next++ % sc->n;
    if (sc->ticket[i]) mtl_present_wait(sc->ticket[i]);
    q_fns(); uint64_t fp = vka_fp_host(NULL);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &sc->acq[i], .signalSemaphoreCount = sem ? 1 : 0, .pSignalSemaphores = &sem};
    pthread_mutex_lock(&V.qmu); VkResult r = q_submit_locked(1, &si, f); pthread_mutex_unlock(&V.qmu);
    vka_fp_back(fp);
    if (r) { KRED1("acquire: the barrier's submission %d", r); return r; }
    *idx = i; return VK_SUCCESS;
}
VK_REG_BIG(vkAcquireNextImageKHR)
static uint64_t g_frames;
__attribute__((used)) static VkResult h_vkQueuePresentKHR(VkQueue q, const VkPresentInfoKHR *pi) {
    (void)q; if (vka_hung()) return VK_ERROR_DEVICE_LOST;
    q_fns(); uint64_t fp = vka_fp_host(NULL);
    int crop[4]; dm_vi_layer_crop(crop);   // the vi layer crop (hle_vi.c): Super Mario Galaxy shows the top-left 1280x720 of its 1920x1080 swapchain in handheld mode
    VkResult res = VK_SUCCESS;
    for (uint32_t s = 0; s < pi->swapchainCount; s++) {
        vkg_swap *sc = (vkg_swap *)(uintptr_t)pi->pSwapchains[s]; uint32_t k = pi->pImageIndices[s]; VkResult r = VK_ERROR_OUT_OF_DATE_KHR;
        if (k < sc->n) {
            // The game's wait semaphores, then back to GENERAL: the present's copy, later on the same queue, is behind that barrier
            VkPipelineStageFlags st[16]; uint32_t nw = s ? 0 : umin(pi->waitSemaphoreCount, 16);
            for (uint32_t w = 0; w < nw; w++) st[w] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            if (!s && pi->waitSemaphoreCount > 16) KRED1("present waits for %u semaphores: 16 are waited for", pi->waitSemaphoreCount);
            VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = nw, .pWaitSemaphores = pi->pWaitSemaphores, .pWaitDstStageMask = st,
                               .commandBufferCount = 1, .pCommandBuffers = &sc->pres[k]};
            pthread_mutex_lock(&V.qmu); r = q_submit_locked(1, &si, VK_NULL_HANDLE); pthread_mutex_unlock(&V.qmu);
            if (!r) {
                const vka_img *im = sc->im[k];
                int fit = crop[2] > 0 && crop[3] > 0 && (uint32_t)(crop[0] + crop[2]) <= im->w && (uint32_t)(crop[1] + crop[3]) <= im->h;
                sc->ticket[k] = vka_present_src(sc->im[k], 1.0 / mtl_fps_target(), fit ? crop : NULL);
            } else KRED1("present: the barrier's submission %d", r);
        }
        if (pi->pResults) pi->pResults[s] = r;
        if (r && !res) res = r;
    }
    vka_fp_back(fp);
    uint64_t fr = ++g_frames;
    if (fr <= 3 || fr % 600 == 0) KLOG("present %llu", (unsigned long long)fr);
    return res;
}
VK_REG_BIG(vkQueuePresentKHR)

// ---------- Function lookup ----------
static void *vk_lookup(const char *name) {
    if (!name || strncmp(name, "vk", 2)) return NULL;
    void *fn = NULL; size_t n = strlen(name);
    for (int pass = 0; pass < 2 && !fn; pass++) {
        size_t len = pass ? n - 3 : n;
        if (pass && (n < 4 || strcmp(name + n - 3, "KHR"))) break;   // second pass: an extension function promoted to core under the name without KHR
        for (const hle_ent *e = __start_swvkn; e && e < __stop_swvkn && !fn; e++) if (!strncmp(e->name, name, len) && !e->name[len]) fn = e->fn;
    }
    static const char *seen[512]; static int nseen; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    int known = 0; for (int i = 0; i < nseen; i++) if (!strcmp(seen[i], name)) { known = 1; break; }
    if (!known && nseen < 512) { seen[nseen++] = strdup(name); if (fn) KLOG("lookup %s", name); else KRED("lookup %s: not in this layer (the game gets NULL)", name); }
    pthread_mutex_unlock(&mu);
    return fn;
}
static PFN_vkVoidFunction h_vkGetInstanceProcAddr(VkInstance i, const char *name) { (void)i; return (PFN_vkVoidFunction)vk_lookup(name); }
VK_REG(vkGetInstanceProcAddr)
static PFN_vkVoidFunction h_vkGetDeviceProcAddr(VkDevice d, const char *name) { (void)d; return (PFN_vkVoidFunction)vk_lookup(name); }
VK_REG(vkGetDeviceProcAddr)
#endif
