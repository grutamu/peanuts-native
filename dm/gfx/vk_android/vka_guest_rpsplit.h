// transfers and barriers a guest records inside a render pass. Included by vka_guest.c only (it uses the loader's entries).
// Hagi copies from its EFB with vkCmdCopyImage (and records pipeline barriers) between vkCmdBeginRenderPass and vkCmdEndRenderPass, which Vulkan does not
// allow and NVIDIA's driver runs. On a tiler the pass's attachments are in tile memory until it ends, so such a copy reads what memory held before the
// pass. As hle_vk.m does on Metal: a transfer or barrier inside a pass suspends it (ends it, the attachments stored), runs as recorded, and the next command
// that needs the pass resumes it with a variant whose attachments are loaded. A render pass that has been suspended once begins from then on as a variant
// that stores every attachment (its own store ops could drop a depth buffer the rest of the pass still tests against); until then its first suspension can
// lose what its store ops drop. The recording thread's open pass is the command buffer's (a command buffer is recorded on one thread at a time).
// Passes with one subpass and no input or resolve attachments only. DM_GUEST_VK_RP_SPLIT=0 leaves the commands where the game put them.
#pragma once

#define RS_FNS(X) X(vkCreateRenderPass) X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdPipelineBarrier) X(vkCmdCopyImage) X(vkCmdCopyBufferToImage) \
    X(vkCmdCopyImageToBuffer) X(vkCmdBlitImage) X(vkCmdResolveImage) X(vkCmdCopyBuffer) X(vkCmdUpdateBuffer) X(vkCmdFillBuffer) X(vkCmdClearColorImage) \
    X(vkCmdClearDepthStencilImage) X(vkCmdDraw) X(vkCmdDrawIndexed) X(vkCmdDrawIndirect) X(vkCmdDrawIndexedIndirect) X(vkCmdClearAttachments) \
    X(vkCmdNextSubpass) X(vkCmdExecuteCommands)
#define RS_DECL(f) static PFN_##f rsr_##f;   // the loader's own
RS_FNS(RS_DECL)
#undef RS_DECL
static int rs_on;
static void rs_load(void *lib, int on) {   // on: DM_GUEST_VK_RP_SPLIT is not 0 (vka_guest.c)
    rs_on = on;
#define RS_LOAD(f) rsr_##f = (PFN_##f)dlsym(lib, #f); if (!rsr_##f) rs_on = 0;
    RS_FNS(RS_LOAD)
#undef RS_LOAD
}

typedef struct {
    VkRenderPass rp, store, resume;   // the game's; every attachment stored; every attachment loaded (its initial layouts the store variant's final ones)
    VkDevice dev; uint32_t natt; VkAttachmentDescription att[8]; VkRenderPassCreateInfo ci; VkSubpassDescription sub; VkAttachmentReference refs[9];
    _Atomic int splits;
} rs_pass;
#define RS_N 1024
static rs_pass *_Atomic rs_tab[RS_N];
static pthread_mutex_t rs_mu = PTHREAD_MUTEX_INITIALIZER;
static unsigned rs_slot(VkRenderPass rp) { uint64_t h = (uint64_t)rp; h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; return (unsigned)(h >> 40) % RS_N; }
static rs_pass *rs_find(VkRenderPass rp) {
    for (unsigned i = rs_slot(rp), n = 0; n < RS_N; i = (i + 1) % RS_N, n++) { rs_pass *r = atomic_load(&rs_tab[i]); if (!r) return NULL; if (r->rp == rp) return r; }
    return NULL;
}
static VkResult rs_vkCreateRenderPass(VkDevice d, const VkRenderPassCreateInfo *ci, const VkAllocationCallbacks *a, VkRenderPass *out) {
    (void)a; VkResult r = rsr_vkCreateRenderPass(d, ci, NULL, out);
    if (r != VK_SUCCESS || ci->attachmentCount > 8 || ci->subpassCount != 1) return r;
    const VkSubpassDescription *s = ci->pSubpasses;
    uint32_t nref = s->colorAttachmentCount + (s->pDepthStencilAttachment ? 1 : 0);
    if (s->inputAttachmentCount || s->pResolveAttachments || nref > 9) return r;
    rs_pass *p = calloc(1, sizeof *p);
    if (!p) return r;
    p->rp = *out; p->dev = d; p->natt = ci->attachmentCount; memcpy(p->att, ci->pAttachments, ci->attachmentCount * sizeof *p->att);
    memcpy(p->refs, s->pColorAttachments, s->colorAttachmentCount * sizeof *p->refs);
    if (s->pDepthStencilAttachment) p->refs[s->colorAttachmentCount] = *s->pDepthStencilAttachment;
    p->sub = *s; p->sub.pColorAttachments = p->refs; p->sub.pDepthStencilAttachment = s->pDepthStencilAttachment ? &p->refs[s->colorAttachmentCount] : NULL;
    p->ci = *ci; p->ci.pNext = NULL; p->ci.pAttachments = p->att; p->ci.pSubpasses = &p->sub; p->ci.dependencyCount = 0; p->ci.pDependencies = NULL;
    pthread_mutex_lock(&rs_mu);
    for (unsigned i = rs_slot(*out), n = 0; n < RS_N; i = (i + 1) % RS_N, n++) {
        rs_pass *o = atomic_load(&rs_tab[i]);
        if (!o || o->rp == *out) { atomic_store(&rs_tab[i], p); p = NULL; break; }   // a handle the driver gave out again replaces its old entry (that one is leaked: a reader may hold it)
    }
    pthread_mutex_unlock(&rs_mu);
    if (p) { static int told; if (!told++) VRED("guest render passes: more than %d, the rest are not split around transfers", RS_N); free(p); }
    return r;
}
// The variants, made at a pass's first suspension (under rs_mu)
static int rs_variants(rs_pass *p) {
    if (p->resume) return 1;
    VkAttachmentDescription st[8], re[8];
    for (uint32_t i = 0; i < p->natt; i++) {
        st[i] = p->att[i]; st[i].storeOp = st[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        re[i] = p->att[i]; re[i].loadOp = re[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD; re[i].initialLayout = st[i].finalLayout;
        if (re[i].initialLayout == VK_IMAGE_LAYOUT_UNDEFINED) re[i].initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    VkRenderPassCreateInfo c1 = p->ci, c2 = p->ci; c1.pAttachments = st; c2.pAttachments = re;
    VkRenderPass s = VK_NULL_HANDLE, r2 = VK_NULL_HANDLE;
    VkResult r = rsr_vkCreateRenderPass(p->dev, &c1, NULL, &s);
    if (r == VK_SUCCESS) r = rsr_vkCreateRenderPass(p->dev, &c2, NULL, &r2);
    if (r != VK_SUCCESS) { VRED("guest render pass variants: %d", r); return 0; }
    p->store = s; p->resume = r2;
    return 1;
}
static __thread VkCommandBuffer rs_cb; static __thread VkRenderPassBeginInfo rs_bi; static __thread rs_pass *rs_p; static __thread int rs_susp; static __thread VkSubpassContents rs_sc;
static _Atomic uint64_t rs_count;
static const VkMemoryBarrier rs_full = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
static void rs_vkCmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, VkSubpassContents sc) {
    rs_cb = cb; rs_bi = *bi; rs_bi.pNext = NULL; rs_susp = 0; rs_sc = sc; rs_p = rs_find(bi->renderPass);
    VkRenderPassBeginInfo b2 = *bi;
    if (rs_p && atomic_load_explicit(&rs_p->splits, memory_order_relaxed) && rs_p->store) b2.renderPass = rs_p->store;
    rsr_vkCmdBeginRenderPass(cb, &b2, sc);
}
// A transfer or barrier is about to be recorded on cb: suspend its open pass
static void rs_suspend(VkCommandBuffer cb) {
    if (rs_cb != cb || rs_susp || !rs_p) return;
    if (!atomic_fetch_add(&rs_p->splits, 1)) { pthread_mutex_lock(&rs_mu); int ok = rs_variants(rs_p); pthread_mutex_unlock(&rs_mu); if (!ok) return; }
    if (!rs_p->resume) return;
    rsr_vkCmdEndRenderPass(cb);
    rsr_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &rs_full, 0, NULL, 0, NULL);   // the stores, then the transfer
    rs_susp = 1;
    uint64_t n = atomic_fetch_add(&rs_count, 1) + 1;
    if (n <= 2 || !(n & (n - 1))) VLOG("guest render pass suspended around a transfer or barrier (%llu so far)", (unsigned long long)n);
}
// A command that needs the pass: resume it with its attachments loaded
static void rs_resume(VkCommandBuffer cb) {
    if (rs_cb != cb || !rs_susp) return;
    rsr_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &rs_full, 0, NULL, 0, NULL);   // the transfers, then the loads
    VkRenderPassBeginInfo b2 = rs_bi; b2.renderPass = rs_p->resume; b2.clearValueCount = 0; b2.pClearValues = NULL;
    rsr_vkCmdBeginRenderPass(cb, &b2, rs_sc);
    rs_susp = 0;
}
static void rs_vkCmdEndRenderPass_guest(VkCommandBuffer cb) {
    if (rs_cb == cb) { rs_resume(cb); rs_cb = VK_NULL_HANDLE; rs_p = NULL; }   // a suspended pass ends as itself: its store ops and final layouts
    rsr_vkCmdEndRenderPass(cb);
}
#define RS_IN(cb) do { if (rs_cb == (cb)) rs_suspend(cb); } while (0)
#define RS_NEED(cb) do { if (rs_cb == (cb) && rs_susp) rs_resume(cb); } while (0)
static void rs_g_vkCmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags df, uint32_t nm, const VkMemoryBarrier *m,
                                      uint32_t nb, const VkBufferMemoryBarrier *b, uint32_t ni, const VkImageMemoryBarrier *im) { RS_IN(cb); rsr_vkCmdPipelineBarrier(cb, ss, ds, df, nm, m, nb, b, ni, im); }
static void rs_g_vkCmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageCopy *r) { RS_IN(cb); rsr_vkCmdCopyImage(cb, s, sl, d, dl, n, r); }
static void rs_g_vkCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t n, const VkBufferImageCopy *r) { RS_IN(cb); rsr_vkCmdCopyBufferToImage(cb, s, d, dl, n, r); }
static void rs_g_vkCmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t n, const VkBufferImageCopy *r) { RS_IN(cb); rsr_vkCmdCopyImageToBuffer(cb, s, sl, d, n, r); }
static void rs_g_vkCmdBlitImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageBlit *r, VkFilter f) { RS_IN(cb); rsr_vkCmdBlitImage(cb, s, sl, d, dl, n, r, f); }
static void rs_g_vkCmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageResolve *r) { RS_IN(cb); rsr_vkCmdResolveImage(cb, s, sl, d, dl, n, r); }
static void rs_g_vkCmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t n, const VkBufferCopy *r) { RS_IN(cb); rsr_vkCmdCopyBuffer(cb, s, d, n, r); }
static void rs_g_vkCmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize n, const void *p) { RS_IN(cb); rsr_vkCmdUpdateBuffer(cb, b, o, n, p); }
static void rs_g_vkCmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize n, uint32_t v) { RS_IN(cb); rsr_vkCmdFillBuffer(cb, b, o, n, v); }
static void rs_g_vkCmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue *v, uint32_t n, const VkImageSubresourceRange *r) { RS_IN(cb); rsr_vkCmdClearColorImage(cb, i, l, v, n, r); }
static void rs_g_vkCmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearDepthStencilValue *v, uint32_t n, const VkImageSubresourceRange *r) { RS_IN(cb); rsr_vkCmdClearDepthStencilImage(cb, i, l, v, n, r); }
static void rs_g_vkCmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) { RS_NEED(cb); rsr_vkCmdDraw(cb, vc, ic, fv, fi); }
static void rs_g_vkCmdDrawIndexed(VkCommandBuffer cb, uint32_t n, uint32_t ic, uint32_t fi, int32_t vo, uint32_t fin) { RS_NEED(cb); rsr_vkCmdDrawIndexed(cb, n, ic, fi, vo, fin); }
static void rs_g_vkCmdDrawIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s) { RS_NEED(cb); rsr_vkCmdDrawIndirect(cb, b, o, n, s); }
static void rs_g_vkCmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s) { RS_NEED(cb); rsr_vkCmdDrawIndexedIndirect(cb, b, o, n, s); }
static void rs_g_vkCmdClearAttachments(VkCommandBuffer cb, uint32_t na, const VkClearAttachment *a, uint32_t nr, const VkClearRect *r) { RS_NEED(cb); rsr_vkCmdClearAttachments(cb, na, a, nr, r); }
static void rs_g_vkCmdNextSubpass(VkCommandBuffer cb, VkSubpassContents sc) { RS_NEED(cb); rsr_vkCmdNextSubpass(cb, sc); }
static void rs_g_vkCmdExecuteCommands(VkCommandBuffer cb, uint32_t n, const VkCommandBuffer *s) { RS_NEED(cb); rsr_vkCmdExecuteCommands(cb, n, s); }
#undef RS_IN
#undef RS_NEED
// The entry for a name this file wraps, NULL for any other or while it is off
static void *rs_wrapped(const char *name) {
    if (!rs_on) return NULL;
    if (!strcmp(name, "vkCreateRenderPass")) return (void *)rs_vkCreateRenderPass;
    if (!strcmp(name, "vkCmdBeginRenderPass")) return (void *)rs_vkCmdBeginRenderPass;
    if (!strcmp(name, "vkCmdEndRenderPass")) return (void *)rs_vkCmdEndRenderPass_guest;
#define RS_W(f) if (!strcmp(name, #f)) return (void *)rs_g_##f;
    RS_W(vkCmdPipelineBarrier) RS_W(vkCmdCopyImage) RS_W(vkCmdCopyBufferToImage) RS_W(vkCmdCopyImageToBuffer) RS_W(vkCmdBlitImage) RS_W(vkCmdResolveImage)
    RS_W(vkCmdCopyBuffer) RS_W(vkCmdUpdateBuffer) RS_W(vkCmdFillBuffer) RS_W(vkCmdClearColorImage) RS_W(vkCmdClearDepthStencilImage) RS_W(vkCmdDraw)
    RS_W(vkCmdDrawIndexed) RS_W(vkCmdDrawIndirect) RS_W(vkCmdDrawIndexedIndirect) RS_W(vkCmdClearAttachments) RS_W(vkCmdNextSubpass) RS_W(vkCmdExecuteCommands)
#undef RS_W
    return NULL;
}
