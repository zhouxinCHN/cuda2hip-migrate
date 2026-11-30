"""Positive, negative and idempotence tests for every deterministic rule."""

from __future__ import annotations

import unittest

from rocm10_samples_compat.rules import RULE_IDS, apply_post_hipify_rules, rule_hits
from rocm10_samples_compat.rules import (
    builtin_types,
    cublas,
    cudart_cb,
    grid_constant,
    hostmalloc,
    profiler,
    ptx_intrinsics,
    warp_vote_mask,
)


class CublasIncludeRuleTests(unittest.TestCase):
    def test_rewrites_hipify_include(self) -> None:
        text = "#include <hipblas.h>\nint main() { return 0; }\n"
        updated, changes = cublas.apply(text)
        self.assertIn("#include <hipblas/hipblas.h>", updated)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].rule_id, cublas.RULE_ID)
        self.assertEqual(changes[0].line, 1)

    def test_leaves_correct_include_alone(self) -> None:
        text = "#include <hipblas/hipblas.h>\n"
        updated, changes = cublas.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_ignores_comment_and_string(self) -> None:
        text = (
            "// #include <hipblas.h>\n"
            'const char *doc = "#include <hipblas.h>";\n'
            "/* #include <hipblas.h> */\n"
        )
        updated, changes = cublas.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_is_idempotent(self) -> None:
        text = "#include <hipblas.h>\n"
        once, _ = cublas.apply(text)
        twice, changes = cublas.apply(once)
        self.assertEqual(once, twice)
        self.assertEqual(changes, [])


class HostMallocArityRuleTests(unittest.TestCase):
    def test_removes_redundant_zero_argument(self) -> None:
        text = "hipHostMalloc(&ptr, size, 0, hipHostMallocDefault);\n"
        updated, changes = hostmalloc.apply(text)
        self.assertEqual(updated, "hipHostMalloc(&ptr, size, hipHostMallocDefault);\n")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].rule_id, hostmalloc.RULE_ID)

    def test_keeps_unexpected_four_argument_form(self) -> None:
        text = "hipHostMalloc(&ptr, size, 4, hipHostMallocDefault);\n"
        updated, changes = hostmalloc.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_keeps_three_argument_form(self) -> None:
        text = "hipHostMalloc(&ptr, size, hipHostMallocDefault);\n"
        updated, changes = hostmalloc.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_ignores_comment_and_string(self) -> None:
        text = (
            "// hipHostMalloc(&p, 1, 0, hipHostMallocDefault);\n"
            'const char *doc = "hipHostMalloc(&p, 1, 0, hipHostMallocDefault)";\n'
        )
        updated, changes = hostmalloc.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_ignores_member_call(self) -> None:
        text = "wrapper.hipHostMalloc(&ptr, size, 0, hipHostMallocDefault);\n"
        updated, changes = hostmalloc.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_handles_nested_arguments(self) -> None:
        text = "hipHostMalloc(&ptr, sizeof(float) * n, 0, hipHostMallocDefault);\n"
        updated, _changes = hostmalloc.apply(text)
        self.assertEqual(updated, "hipHostMalloc(&ptr, sizeof(float) * n, hipHostMallocDefault);\n")

    def test_is_idempotent(self) -> None:
        text = "hipHostMalloc(&ptr, size, 0, hipHostMallocDefault);\n"
        once, _ = hostmalloc.apply(text)
        twice, changes = hostmalloc.apply(once)
        self.assertEqual(once, twice)
        self.assertEqual(changes, [])


class BuiltinTypesRuleTests(unittest.TestCase):
    def test_rewrites_cuda_only_include(self) -> None:
        text = "#include <builtin_types.h>\n"
        updated, changes = builtin_types.apply(text)
        self.assertEqual(updated, "#include <hip/hip_vector_types.h>\n")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].rule_id, builtin_types.RULE_ID)
        self.assertEqual(changes[0].line, 1)

    def test_leaves_mapped_include_alone(self) -> None:
        text = "#include <hip/hip_vector_types.h>\n"
        updated, changes = builtin_types.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_ignores_comment_and_string(self) -> None:
        text = (
            "// #include <builtin_types.h>\n"
            'const char *doc = "#include <builtin_types.h>";\n'
        )
        updated, changes = builtin_types.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_is_idempotent(self) -> None:
        once, _ = builtin_types.apply("#include <builtin_types.h>\n")
        twice, changes = builtin_types.apply(once)
        self.assertEqual(once, twice)
        self.assertEqual(changes, [])


class CudartCbRuleTests(unittest.TestCase):
    def test_removes_calling_convention_token(self) -> None:
        text = "void CUDART_CB myHostNodeCallback(void *data) {}\n"
        updated, changes = cudart_cb.apply(text)
        self.assertEqual(updated, "void myHostNodeCallback(void *data) {}\n")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].rule_id, cudart_cb.RULE_ID)
        self.assertEqual(changes[0].line, 1)
        self.assertEqual(changes[0].before, "CUDART_CB")

    def test_removes_every_occurrence(self) -> None:
        text = "void CUDART_CB a(void*);\nvoid CUDART_CB b(void*);\n"
        updated, changes = cudart_cb.apply(text)
        self.assertEqual(updated, "void a(void*);\nvoid b(void*);\n")
        self.assertEqual([change.line for change in changes], [1, 2])

    def test_keeps_prefixed_identifiers(self) -> None:
        text = "void MY_CUDART_CB f(void*);\nint CUDART_CB_extra = 0;\n"
        updated, changes = cudart_cb.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_ignores_comment_string_and_qualified_name(self) -> None:
        text = (
            "// void CUDART_CB f(void*);\n"
            'const char *doc = "void CUDART_CB f(void*);";\n'
            "/* void CUDART_CB f(void*); */\n"
            "void ns::CUDART_CB();\n"
        )
        updated, changes = cudart_cb.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_is_idempotent(self) -> None:
        text = "void CUDART_CB myHostNodeCallback(void *data) {}\n"
        once, _ = cudart_cb.apply(text)
        twice, changes = cudart_cb.apply(once)
        self.assertEqual(once, twice)
        self.assertEqual(changes, [])


class GridConstantRuleTests(unittest.TestCase):
    def test_removes_parameter_qualifier(self) -> None:
        text = "__global__ void k(__grid_constant__ const param_t p) {}\n"
        updated, changes = grid_constant.apply(text)
        self.assertEqual(updated, "__global__ void k(const param_t p) {}\n")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].rule_id, grid_constant.RULE_ID)
        self.assertEqual(changes[0].line, 1)
        self.assertEqual(changes[0].before, "__grid_constant__")

    def test_removes_every_occurrence(self) -> None:
        text = (
            "__global__ void a(__grid_constant__ const A p) {}\n"
            "__global__ void b(__grid_constant__ const B p) {}\n"
        )
        updated, changes = grid_constant.apply(text)
        self.assertEqual(
            updated,
            "__global__ void a(const A p) {}\n__global__ void b(const B p) {}\n",
        )
        self.assertEqual([change.line for change in changes], [1, 2])

    def test_keeps_prefixed_identifiers(self) -> None:
        text = "int __grid_constant___x = 0;\nvoid f(__grid_constant__builtin *p);\n"
        updated, changes = grid_constant.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_ignores_comment_string_and_qualified_name(self) -> None:
        text = (
            "// __grid_constant__ const T p\n"
            'const char *doc = "__grid_constant__ const T p";\n'
            "/* __grid_constant__ const T p */\n"
            "void ns::__grid_constant__();\n"
        )
        updated, changes = grid_constant.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_is_idempotent(self) -> None:
        text = "__global__ void k(__grid_constant__ const param_t p) {}\n"
        once, _ = grid_constant.apply(text)
        twice, changes = grid_constant.apply(once)
        self.assertEqual(once, twice)
        self.assertEqual(changes, [])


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


class WarpVoteMaskRuleTests(unittest.TestCase):
    def test_widens_every_vote_intrinsic(self) -> None:
        text = (
            "int mask = 0xffffffff;\n"
            "result[tx] = __any_sync(mask, input[tx]);\n"
            "result[tx] = __all_sync(mask, input[tx]);\n"
            "flags = __ballot_sync(mask, input[tx] != 0);\n"
        )
        updated, changes = warp_vote_mask.apply(text)
        self.assertIn("__any_sync((unsigned long long)mask, input[tx])", updated)
        self.assertIn("__all_sync((unsigned long long)mask, input[tx])", updated)
        self.assertIn("__ballot_sync((unsigned long long)mask, input[tx] != 0)", updated)
        self.assertEqual(len(changes), 3)
        self.assertEqual({change.rule_id for change in changes}, {warp_vote_mask.RULE_ID})
        self.assertEqual([change.line for change in changes], [2, 3, 4])
        self.assertEqual(changes[0].before, "mask")
        self.assertEqual(changes[0].after, "(unsigned long long)mask")

    def test_keeps_the_declaration_untouched(self) -> None:
        text = "int mask   = 0xffffffff;\n"
        updated, changes = warp_vote_mask.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_leaves_an_already_wide_mask_alone(self) -> None:
        for cast in ("(unsigned long long)", "(unsigned long)", "(long long)"):
            with self.subTest(cast=cast):
                text = f"result[tx] = __any_sync({cast}mask, input[tx]);\n"
                updated, changes = warp_vote_mask.apply(text)
                self.assertEqual(updated, text)
                self.assertEqual(changes, [])

    def test_ignores_comment_string_and_unrelated_names(self) -> None:
        text = (
            "// __any_sync(mask, pred)\n"
            'const char *doc = "__all_sync(mask, pred)";\n'
            "/* __ballot_sync(mask, pred) */\n"
            "int v = __any(mask);\n"
            "int w = obj.__any_sync(mask, pred);\n"
        )
        updated, changes = warp_vote_mask.apply(text)
        self.assertEqual(updated, text)
        self.assertEqual(changes, [])

    def test_handles_nested_arguments_and_line_breaks(self) -> None:
        text = "__any_sync(\n    pick(a, b),\n    value[i]);\n"
        updated, changes = warp_vote_mask.apply(text)
        self.assertEqual(
            updated, "__any_sync(\n    (unsigned long long)pick(a, b),\n    value[i]);\n"
        )
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].before, "pick(a, b)")

    def test_is_idempotent(self) -> None:
        text = "result[tx] = __any_sync(mask, input[tx]);\n"
        once, _ = warp_vote_mask.apply(text)
        twice, changes = warp_vote_mask.apply(once)
        self.assertEqual(once, twice)
        self.assertEqual(changes, [])


class RegistryTests(unittest.TestCase):
    def test_registry_order_is_stable_and_unique(self) -> None:
        self.assertEqual(len(RULE_IDS), len(set(RULE_IDS)))
        self.assertEqual(
            RULE_IDS,
            (
                builtin_types.RULE_ID,
                cublas.RULE_ID,
                cudart_cb.RULE_ID,
                grid_constant.RULE_ID,
                hostmalloc.RULE_ID,
                profiler.RULE_ID,
                ptx_intrinsics.RULE_ID,
                warp_vote_mask.RULE_ID,
            ),
        )

    def test_registry_is_idempotent(self) -> None:
        text = (
            "#include <hipblas.h>\n"
            "hipHostMalloc(&ptr, size, 0, hipHostMallocDefault);\n"
        )
        once, first = apply_post_hipify_rules(text)
        twice, second = apply_post_hipify_rules(once)
        self.assertEqual(once, twice)
        self.assertEqual(second, [])
        self.assertEqual(rule_hits(first), {cublas.RULE_ID: 1, hostmalloc.RULE_ID: 1})


if __name__ == "__main__":
    unittest.main()
