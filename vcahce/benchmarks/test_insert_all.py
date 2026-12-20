"""
测试 Insert All 模式是否正常工作
"""
import sys
import os

benchmarks_dir = os.path.dirname(os.path.abspath(__file__))
vcahce_dir = os.path.dirname(benchmarks_dir)
sys.path.insert(0, vcahce_dir)

from vcache.vcache_policy.strategies.verified import VerifiedDecisionPolicy
from vcache.vcache_policy.strategies.verified_insert_all import InsertAllVerifiedDecisionPolicy
from vcache.inference_engine.strategies.benchmark import BenchmarkInferenceEngine
from vcache.vcache_core.cache.embedding_engine.strategies.benchmark import BenchmarkEmbeddingEngine
from vcache.vcache_core.cache.embedding_store.vector_db import HNSWLibVectorDB, SimilarityMetricType
from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage import InMemoryEmbeddingMetadataStorage
from vcache.vcache_core.cache.cache import Cache
from vcache.vcache_core.similarity_evaluator.strategies.string_comparison import StringComparisonSimilarityEvaluator

print("=" * 80)
print("测试 Insert All 模式")
print("=" * 80)

# 创建测试数据
test_prompts = [
    "What is Python?",
    "What is Java?",
    "What is C++?",
    "What is JavaScript?",
    "What is Python?",  # 重复，应该 cache hit
]

test_responses = [
    "Python is a programming language.",
    "Java is a programming language.",
    "C++ is a programming language.",
    "JavaScript is a programming language.",
    "Python is a programming language.",
]

test_embeddings = [
    [0.1, 0.2, 0.3],
    [0.2, 0.3, 0.4],
    [0.3, 0.4, 0.5],
    [0.4, 0.5, 0.6],
    [0.1, 0.2, 0.3],  # 与第一个相同
]

print("\n1. 测试普通模式 (VerifiedDecisionPolicy)")
print("-" * 80)

# 创建普通模式的 policy
inference_engine = BenchmarkInferenceEngine()
embedding_engine = BenchmarkEmbeddingEngine()
vector_db = HNSWLibVectorDB(similarity_metric_type=SimilarityMetricType.COSINE, max_capacity=1000)
metadata_storage = InMemoryEmbeddingMetadataStorage()
cache = Cache(
    embedding_store=type('EmbeddingStore', (), {
        'vector_db': vector_db,
        'embedding_metadata_storage': metadata_storage,
        'add_embedding': lambda self, emb, prompt, response, id_set: vector_db.add(emb, metadata_storage.add(prompt, response, id_set)),
        'get_knn': lambda self, emb, k: vector_db.get_knn(emb, k),
        'get_metadata': lambda self, id: metadata_storage.get(id),
        'update_metadata': lambda self, id, meta: metadata_storage.update(id, meta),
        'remove': lambda self, id: (vector_db.remove(id), metadata_storage.remove(id)),
        'reset': lambda self: (vector_db.reset(), metadata_storage.reset()),
        'is_empty': lambda self: vector_db.is_empty(),
    })(),
    embedding_engine=embedding_engine,
    eviction_policy=type('NoEviction', (), {'is_evicting': lambda self: False, 'update_eviction_metadata': lambda self, m: None, 'ready_to_evict': lambda self, c: False, 'evict': lambda self, c: None})(),
)

policy = VerifiedDecisionPolicy(delta=0.01)
policy.setup(
    inference_engine=inference_engine,
    cache=cache,
    similarity_evaluator=StringComparisonSimilarityEvaluator(),
)

cache_size_normal = []
for i, (prompt, response, embedding) in enumerate(zip(test_prompts, test_responses, test_embeddings)):
    embedding_engine.set_next_embedding(embedding)
    inference_engine.set_next_response(response)
    
    is_hit, returned_response, _ = policy.process_request(prompt, None, i)
    cache_size = cache.embedding_store.vector_db.size()
    cache_size_normal.append(cache_size)
    
    print(f"  Sample {i+1}: {'HIT' if is_hit else 'MISS':<4} | Cache size: {cache_size}")

print(f"\n  最终缓存大小: {cache_size_normal[-1]}")

print("\n2. 测试 Insert All 模式 (InsertAllVerifiedDecisionPolicy)")
print("-" * 80)

# 重置缓存
cache.embedding_store.reset()

# 创建 Insert All 模式的 policy
policy_insert_all = InsertAllVerifiedDecisionPolicy(delta=0.01)
policy_insert_all.setup(
    inference_engine=inference_engine,
    cache=cache,
    similarity_evaluator=StringComparisonSimilarityEvaluator(),
)

cache_size_insert_all = []
for i, (prompt, response, embedding) in enumerate(zip(test_prompts, test_responses, test_embeddings)):
    embedding_engine.set_next_embedding(embedding)
    inference_engine.set_next_response(response)
    
    is_hit, returned_response, _ = policy_insert_all.process_request(prompt, None, i)
    cache_size = cache.embedding_store.vector_db.size()
    cache_size_insert_all.append(cache_size)
    
    print(f"  Sample {i+1}: {'HIT' if is_hit else 'MISS':<4} | Cache size: {cache_size}")

print(f"\n  最终缓存大小: {cache_size_insert_all[-1]}")

print("\n3. 对比结果")
print("-" * 80)
print(f"  普通模式最终缓存大小: {cache_size_normal[-1]}")
print(f"  Insert All 模式最终缓存大小: {cache_size_insert_all[-1]}")
print(f"  测试样本数: {len(test_prompts)}")

if cache_size_insert_all[-1] == len(test_prompts):
    print(f"\n  ✓ Insert All 模式正常工作！")
    print(f"  ✓ 每个样本都被插入到缓存中")
else:
    print(f"\n  ✗ Insert All 模式可能有问题")
    print(f"  ✗ 预期缓存大小: {len(test_prompts)}, 实际: {cache_size_insert_all[-1]}")

if cache_size_normal[-1] < cache_size_insert_all[-1]:
    print(f"  ✓ 普通模式的缓存增长较慢（符合预期）")
else:
    print(f"  ⚠️  普通模式的缓存大小异常")

print("\n" + "=" * 80)
print("测试完成！")
print("=" * 80)
