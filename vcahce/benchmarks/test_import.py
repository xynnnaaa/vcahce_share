#!/usr/bin/env python3
"""
测试导入是否正常工作
"""

import sys
import os

# 添加 vcahce 目录到 Python 路径
benchmarks_dir = os.path.dirname(os.path.abspath(__file__))
vcahce_dir = os.path.dirname(benchmarks_dir)
sys.path.insert(0, vcahce_dir)

print("=" * 80)
print("测试模块导入")
print("=" * 80)

print(f"\nbenchmarks_dir: {benchmarks_dir}")
print(f"vcahce_dir: {vcahce_dir}")
print(f"\nPython path:")
for i, p in enumerate(sys.path[:5]):
    print(f"  {i}. {p}")

print("\n" + "=" * 80)
print("测试导入 vcache 模块")
print("=" * 80)

try:
    import vcache
    print("✓ 成功导入 vcache")
    print(f"  位置: {vcache.__file__}")
except ImportError as e:
    print(f"✗ 导入 vcache 失败: {e}")
    sys.exit(1)

print("\n" + "=" * 80)
print("测试导入 TransformersLocalInferenceEngine")
print("=" * 80)

try:
    from vcache.inference_engine.strategies.transformers_local import TransformersLocalInferenceEngine
    print("✓ 成功导入 TransformersLocalInferenceEngine")
    print(f"  类: {TransformersLocalInferenceEngine}")
except ImportError as e:
    print(f"✗ 导入 TransformersLocalInferenceEngine 失败: {e}")
    print("\n可能的原因:")
    print("  1. transformers_local.py 文件不存在")
    print("  2. __init__.py 没有导出这个类")
    print("  3. Python 路径设置不正确")
    sys.exit(1)

print("\n" + "=" * 80)
print("测试导入其他必需模块")
print("=" * 80)

modules_to_test = [
    ("vcache.config", "VCacheConfig"),
    ("vcache.main", "VCache"),
    ("vcache.inference_engine.strategies.benchmark", "BenchmarkInferenceEngine"),
    ("vcache.vcache_core.cache.embedding_engine.strategies.bge", "BGEEmbeddingEngine"),
]

all_ok = True
for module_name, class_name in modules_to_test:
    try:
        module = __import__(module_name, fromlist=[class_name])
        cls = getattr(module, class_name)
        print(f"✓ {module_name}.{class_name}")
    except Exception as e:
        print(f"✗ {module_name}.{class_name}: {e}")
        all_ok = False

print("\n" + "=" * 80)
if all_ok:
    print("✓ 所有导入测试通过！")
else:
    print("✗ 部分导入测试失败")
print("=" * 80)
