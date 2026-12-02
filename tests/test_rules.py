"""Tests for the deterministic post-HIPIFY rule registry (HIP-PTX-INTRINSIC-001 only)."""

from __future__ import annotations

import unittest

from rocm10_samples_compat.rules import (
    RULE_IDS,
    apply_post_hipify_rules,
    ptx_intrinsics,
    rule_hits,
)


class PtxIntrinsicRuleTests(unittest.TestCase):
    def test_rewrites_laneid_idiom(self) -> None:
        text = (
            "    unsigned int laneid;\n"
            '    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));\n'
            "    d_ptr[elemID] = laneid;\n"
        )
        updated, changes = ptx_intrinsics.apply(text)
        self.assertIn("    laneid = __lane_id();\n", updated)
        self.assertNotIn("asm(", updated)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].rule_id, ptx_intrinsics.RULE_ID)
        self.assertEqual(changes[0].line, 2)
        self.assertEqual(changes[0].after, "laneid = __lane_id()")

    def test_tolerates_formatting(self) -> None:
        text = 'asm( "mov.u32  %0,  %%laneid;" : "=r" ( w ) );\n'
        updated, changes = ptx_intrinsics.apply(text)
        self.assertEqual(updated, "w = __lane_id();\n")
        self.assertEqual(len(changes), 1)

    def test_leaves_unknown_ptx_alone(self) -> None:
        text = (
            'asm("mov.u32 %0, %%smid;" : "=r"(smid));\n'
            'asm("bar.sync 0;");\n'
            'asm volatile("mov.u32 %0, %%laneid;" : "=r"(laneid));\n'
        )
        updated, changes = ptx_intrinsics.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_leaves_other_operand_forms_alone(self) -> None:
        text = (
            'asm("mov.u32 %0, %%laneid;" : "=r"(a), "=r"(b));\n'
            'asm("mov.u32 %0, %%laneid;" : "=l"(a));\n'
            'asm("mov.u32 %0, %%laneid;" : "r"(a));\n'
            'asm("mov.u32 %0, %%laneid;" : "=r"(a[0]));\n'
        )
        updated, changes = ptx_intrinsics.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_ignores_comment_and_string(self) -> None:
        text = (
            '// asm("mov.u32 %0, %%laneid;" : "=r"(laneid));\n'
            'const char *doc = "asm(\\"mov.u32 %0, %%laneid;\\" : \\"=r\\"(l));";\n'
        )
        updated, changes = ptx_intrinsics.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_is_idempotent(self) -> None:
        text = 'asm("mov.u32 %0, %%laneid;" : "=r"(laneid));\n'
        once, _ = ptx_intrinsics.apply(text)
        twice, changes = ptx_intrinsics.apply(once)
        self.assertEqual(once, twice)
        self.assertEqual(changes, [])


class RegistryTests(unittest.TestCase):
    def test_only_the_ptx_rule_is_registered(self) -> None:
        self.assertEqual(RULE_IDS, (ptx_intrinsics.RULE_ID,))
        self.assertEqual(ptx_intrinsics.RULE_ID, "HIP-PTX-INTRINSIC-001")

    def test_registry_is_idempotent(self) -> None:
        text = 'asm("mov.u32 %0, %%laneid;" : "=r"(laneid));\n'
        once, first = apply_post_hipify_rules(text)
        twice, second = apply_post_hipify_rules(once)
        self.assertEqual(once, "laneid = __lane_id();\n")
        self.assertEqual(once, twice)
        self.assertEqual(second, [])
        self.assertEqual(rule_hits(first), {ptx_intrinsics.RULE_ID: 1})

    def test_unimplemented_rewrites_are_left_alone(self) -> None:
        text = (
            "#include <hipblas.h>\n"
            "hipHostMalloc(&ptr, size, 0, hipHostMallocDefault);\n"
            "hipProfilerStart();\n"
        )
        updated, changes = apply_post_hipify_rules(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])


if __name__ == "__main__":
    unittest.main()
