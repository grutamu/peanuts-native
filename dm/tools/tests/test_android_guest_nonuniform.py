#!/usr/bin/env python3
# dm/gfx/vk_android/vka_guest_nonuniform.h on a hand-made module: an access chain into a Uniform array of Blocks with a
# variable index (and the load from it) is decorated NonUniform, one with a constant index is not, and the capabilities and extension are added once
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEST = r'''
#include <assert.h>
#include <stdio.h>
#include "vka_guest_nonuniform.h"
#define OP(n, op) ((uint32_t)(n) << 16 | (op))
enum { F = 1, V4 = 2, ST = 3, U = 4, C4 = 5, C0 = 6, ARR = 7, PARR = 8, VAR = 9, PV4 = 10, IDX = 11, CH1 = 12, LD1 = 13, CH2 = 14, LD2 = 15, BOUND = 16 };
static int has_dec(const uint32_t *w, size_t n, uint32_t id) {
    for (size_t i = 5; i < n; i += w[i] >> 16) if ((w[i] & 0xffff) == GNU_OP_DECORATE && w[i + 1] == id && w[i + 2] == GNU_DEC_NONUNIFORM) return 1;
    return 0;
}
static int count_op(const uint32_t *w, size_t n, uint32_t op, uint32_t arg) {
    int c = 0; for (size_t i = 5; i < n; i += w[i] >> 16) if ((w[i] & 0xffff) == op && w[i + 1] == arg) c++;
    return c;
}
int main(void) {
    const uint32_t m[] = {
        0x07230203u, 0x00010000u, 0, BOUND, 0,
        OP(2, GNU_OP_CAPABILITY), 1,                          /* Shader */
        OP(3, 14), 0, 1,                                      /* OpMemoryModel Logical GLSL450 */
        OP(3, GNU_OP_DECORATE), ST, GNU_DEC_BLOCK,
        OP(3, 22), F, 32,                                     /* OpTypeFloat */
        OP(4, 23), V4, F, 4,                                  /* OpTypeVector */
        OP(3, 30), ST, V4,                                    /* OpTypeStruct */
        OP(4, 21), U, 32, 0,                                  /* OpTypeInt */
        OP(4, GNU_OP_CONSTANT), U, C4, 4,
        OP(4, GNU_OP_CONSTANT), U, C0, 0,
        OP(4, GNU_OP_TYPE_ARRAY), ARR, ST, C4,
        OP(4, GNU_OP_TYPE_POINTER), PARR, GNU_SC_UNIFORM, ARR,
        OP(4, GNU_OP_TYPE_POINTER), PV4, GNU_SC_UNIFORM, V4,
        OP(4, GNU_OP_VARIABLE), PARR, VAR, GNU_SC_UNIFORM,
        OP(4, GNU_OP_LOAD), U, IDX, C0,                       /* a value that is not a constant (its source does not matter here) */
        OP(6, GNU_OP_ACCESS_CHAIN), PV4, CH1, VAR, IDX, C0,   /* variable block index: non-uniform */
        OP(4, GNU_OP_LOAD), V4, LD1, CH1,
        OP(6, GNU_OP_ACCESS_CHAIN), PV4, CH2, VAR, C0, C0,    /* constant block index: left alone */
        OP(4, GNU_OP_LOAD), V4, LD2, CH2,
    };
    size_t n = sizeof m / sizeof *m, on = 0; int marked = 0;
    uint32_t *o = guest_spv_nonuniform(m, n, &on, &marked);
    assert(o && marked == 2);
    assert(has_dec(o, on, CH1) && has_dec(o, on, LD1));
    assert(!has_dec(o, on, CH2) && !has_dec(o, on, LD2));
    assert(count_op(o, on, GNU_OP_CAPABILITY, GNU_CAP_SHADER_NONUNIFORM) == 1 && count_op(o, on, GNU_OP_CAPABILITY, GNU_CAP_UBO_ARRAY_NONUNIFORM) == 1);
    int ext = 0; for (size_t i = 5; i < on; i += o[i] >> 16) if ((o[i] & 0xffff) == GNU_OP_EXTENSION && !strcmp((const char *)(o + i + 1), "SPV_EXT_descriptor_indexing")) ext++;
    assert(ext == 1);
    for (size_t i = 5; i < on; i += o[i] >> 16) assert(o[i] >> 16);   /* every instruction well formed */
    /* again on the output: the capabilities and extension are not added twice */
    size_t on2 = 0; int m2 = 0; uint32_t *o2 = guest_spv_nonuniform(o, on, &on2, &m2);
    assert(o2 && count_op(o2, on2, GNU_OP_CAPABILITY, GNU_CAP_SHADER_NONUNIFORM) == 1);
    /* a module without such an access is passed as it is */
    uint32_t plain[] = {0x07230203u, 0x00010000u, 0, 4, 0, OP(2, GNU_OP_CAPABILITY), 1, OP(3, 22), 1, 32};
    size_t pn = 0; int pm = 0;
    assert(!guest_spv_nonuniform(plain, sizeof plain / sizeof *plain, &pn, &pm) && pm == 0);
    /* not SPIR-V */
    uint32_t junk[6] = {1, 2, 3, 4, 5, 6};
    assert(!guest_spv_nonuniform(junk, 6, &pn, &pm));
    free(o); free(o2);
    puts("ok");
    return 0;
}
'''


class GuestNonUniform(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc'), 'C compiler required')
    def test_rewrite(self):
        with tempfile.TemporaryDirectory() as d:
            src, exe = Path(d) / 't.c', Path(d) / 't'
            src.write_text(TEST)
            subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', '-I', str(ROOT / 'dm/gfx/vk_android'), str(src), '-o', str(exe)], check=True)
            self.assertEqual(subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.strip(), 'ok')


if __name__ == '__main__':
    unittest.main()
