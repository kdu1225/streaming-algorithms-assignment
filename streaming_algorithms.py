# %% [markdown]
# 스트리밍 알고리즘 2종 직접 구현 및 비교 실험
# Bloom Filter / Count-Min Sketch | 데이터: 실제 공개 scikit-learn 소스에서 추출한 텍스트 토큰 300,000건
# 학번: 1613675 | 이름: 김동욱
# 데이터 출처: https://github.com/scikit-learn/scikit-learn (BSD-3-Clause)
# 제작한 토큰 이벤트 파일(token_events_300k.txt)의 한 줄을 한 레코드로 처리한다.

# %% imports
from pathlib import Path
from collections import Counter
from array import array
from time import perf_counter
import hashlib
import struct
import sys
import math
import json
import random
import statistics
import platform
import csv

DATA_FILE = Path('token_events_300k.txt')
OUTPUT_DIR = Path('streaming_results')
OUTPUT_DIR.mkdir(exist_ok=True)
SEED = 20261204
N_EXPECTED = 300_000

# %% stream_and_algorithms

def token_stream(path: Path):
    """Generator: yields one text event at a time. No full dataset loaded."""
    with path.open('r', encoding='utf-8') as source:
        for line in source:
            token = line.rstrip('\r\n')
            if token:
                yield token


def stable_hash_pair(value: str):
    """Deterministic 128-bit BLAKE2b; double hashing produces k/d positions."""
    digest = hashlib.blake2b(value.encode('utf-8'), digest_size=16).digest()
    h1, h2 = struct.unpack('<QQ', digest)
    return h1, (h2 | 1)


class BloomFilter:
    """Membership: possibly present/definitely absent. False positives possible."""
    def __init__(self, m_bits, k_hashes):
        self.m = (int(m_bits) + 7) // 8 * 8
        self.k = int(k_hashes)
        self.bits = bytearray(self.m // 8)

    def add(self, token):
        h1, h2 = stable_hash_pair(token)
        for j in range(self.k):
            pos = (h1 + j * h2) % self.m
            self.bits[pos >> 3] |= 1 << (pos & 7)

    def contains(self, token):
        h1, h2 = stable_hash_pair(token)
        for j in range(self.k):
            pos = (h1 + j * h2) % self.m
            if not (self.bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def size_bytes(self):
        # Include bytearray's Python object overhead and backing memory.
        return sys.getsizeof(self.bits)

    def fill_ratio(self):
        return sum(x.bit_count() for x in self.bits) / self.m


class CountMinSketch:
    """Frequency: always an upper bound, due to hash collisions."""
    def __init__(self, width, depth):
        self.w = int(width)
        self.d = int(depth)
        self.rows = [array('I', [0]) * self.w for _ in range(self.d)]

    def add(self, token):
        h1, h2 = stable_hash_pair(token)
        for j, row in enumerate(self.rows):
            row[(h1 + j * h2) % self.w] += 1

    def estimate(self, token):
        h1, h2 = stable_hash_pair(token)
        return min(row[(h1 + j * h2) % self.w] for j, row in enumerate(self.rows))

    def size_bytes(self):
        # List object + C unsigned-int array objects (4 bytes per counter).
        return sys.getsizeof(self.rows) + sum(sys.getsizeof(row) for row in self.rows)

# %% ground_truth
if not DATA_FILE.exists():
    raise FileNotFoundError(
        f'{DATA_FILE} 파일이 없어요. 코랩 왼쪽 파일 메뉴에서 token_events_300k.txt를 올린 뒤 다시 실행하세요.'
    )

start_gt = perf_counter()
exact_counts = Counter()
for token in token_stream(DATA_FILE):
    exact_counts[token] += 1
n_events = sum(exact_counts.values())
exact_set = set(exact_counts)
n_unique = len(exact_set)
gt_time = perf_counter() - start_gt
assert n_events == N_EXPECTED, f'Expected {N_EXPECTED}, got {n_events}'

rng = random.Random(SEED)
positive_queries = rng.sample(sorted(exact_set), min(10_000, n_unique))
negative_queries = []
while len(negative_queries) < 20_000:
    candidate = f'not_in_source_{len(negative_queries)}_{rng.getrandbits(48):012x}'
    if candidate not in exact_set:
        negative_queries.append(candidate)

# Estimator, not the OS process RSS (may share strings).
exact_set_est_bytes = sys.getsizeof(exact_set) + sum(sys.getsizeof(token) for token in exact_set)
exact_counter_est_bytes = sys.getsizeof(exact_counts) + sum(sys.getsizeof(token) + sys.getsizeof(count) for token, count in exact_counts.items())
print(f'데이터: {n_events:,}건, 서로 다른 토큰: {n_unique:,}개')
print(f'정확값 계산: {gt_time:.3f}s | 비교용 set 약 {exact_set_est_bytes/1024:.1f} KiB | Counter 약 {exact_counter_est_bytes/1024:.1f} KiB')
print('정확한 멤버십 검증:',len(positive_queries),'양성 /',len(negative_queries),'음성')

# %% experiments
bloom_configs = [
    ('BF_4b_3hash', 4, 3),
    ('BF_8b_6hash', 8, 6),
    ('BF_12b_8hash', 12, 8),
    ('BF_8b_2hash', 8, 2),
    ('BF_8b_12hash', 8, 12),
]
cms_configs = [
    ('CMS_256x3', 256, 3),
    ('CMS_1024x4', 1024, 4),
    ('CMS_4096x5', 4096, 5),
    ('CMS_1024x2', 1024, 2),
    ('CMS_1024x8', 1024, 8),
]

bloom_results = []
for label, bpe, k in bloom_configs:
    bf = BloomFilter(bpe * n_unique, k)
    t0 = perf_counter()
    processed = 0
    for token in token_stream(DATA_FILE):
        bf.add(token)
        processed += 1
    elapsed = perf_counter() - t0
    assert processed == n_events
    fn = sum(not bf.contains(tok) for tok in positive_queries)
    fp = sum(bf.contains(tok) for tok in negative_queries)
    m = bf.m
    n = n_unique
    theory = (1 - math.exp(-k*n/m))**k
    result = dict(label=label, bpe=bpe, k=k, m_bits=m, n_events=processed,
                  fpr=fp/len(negative_queries), theoretical_fpr=theory,
                  fnr=fn/len(positive_queries), false_positives=fp,
                  positives_tested=len(positive_queries), negatives_tested=len(negative_queries),
                  size_bytes=bf.size_bytes(), elapsed_s=elapsed, throughput_eps=processed/elapsed,
                  bit_fill=bf.fill_ratio())
    bloom_results.append(result)
    print(f"{label}: FPR={result['fpr']:.4%} FNR={result['fnr']:.2%} mem={result['size_bytes']/1024:.1f}KiB time={elapsed:.3f}s")

cms_results = []
for label, w, d in cms_configs:
    cms = CountMinSketch(w, d)
    t0 = perf_counter()
    processed = 0
    for token in token_stream(DATA_FILE):
        cms.add(token)
        processed += 1
    elapsed = perf_counter() - t0
    errors = [cms.estimate(tok) - truth for tok, truth in exact_counts.items()]
    assert processed == n_events and min(errors) >= 0
    errors_sorted = sorted(errors)
    result = dict(label=label, width=w, depth=d, n_events=processed,
                  mae=sum(errors)/len(errors),
                  p95_abs_error=errors_sorted[math.ceil(0.95*len(errors))-1],
                  normalized_absolute_error=sum(errors)/n_events,
                  exact_fraction=sum(e == 0 for e in errors)/len(errors),
                  overestimate_fraction=sum(e>0 for e in errors)/len(errors),
                  max_overestimate=max(errors),
                  size_bytes=cms.size_bytes(), elapsed_s=elapsed, throughput_eps=processed/elapsed)
    cms_results.append(result)
    print(f"{label}: MAE={result['mae']:.3f} exact={result['exact_fraction']:.2%} mem={result['size_bytes']/1024:.1f}KiB time={elapsed:.3f}s")

# %% save_results

def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as wf:
        w = csv.DictWriter(wf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

write_csv(OUTPUT_DIR/'bloom_results.csv', bloom_results)
write_csv(OUTPUT_DIR/'cms_results.csv', cms_results)
metadata_path = Path('dataset_metadata.json')
meta = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
summary = dict(dataset=meta or {'source':'scikit-learn text tokens'}, n_events=n_events,
               n_unique=n_unique, gt_time_s=gt_time, exact_set_est_bytes=exact_set_est_bytes,
               exact_counter_est_bytes=exact_counter_est_bytes,
               n_positive_queries=len(positive_queries), n_negative_queries=len(negative_queries),
               runtime=dict(python=platform.python_version(), system=platform.platform(),
                            machine=platform.machine()),
               bloom=bloom_results, cms=cms_results)
(OUTPUT_DIR/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

# %% charts
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11, 'figure.dpi':130, 'axes.spines.top':False, 'axes.spines.right':False})

fig, ax = plt.subplots(figsize=(8.5,4.5))
for r in bloom_results[:3]:
    ax.scatter(r['size_bytes']/1024, r['fpr']*100, s=100, label=r['label'])
    ax.annotate(f"{r['bpe']} bit/key, k={r['k']}", (r['size_bytes']/1024,r['fpr']*100), xytext=(5,6),textcoords='offset points', fontsize=9)
ax.set_xlabel('Bloom structure memory (KiB)')
ax.set_ylabel('False positive rate (%)')
ax.set_title('Bloom Filter: accuracy vs memory')
ax.grid(alpha=.24)
fig.tight_layout(); fig.savefig(OUTPUT_DIR/'bloom_tradeoff.png',bbox_inches='tight'); plt.show()

fig, ax = plt.subplots(figsize=(8.5,4.5))
for r in cms_results[:3]:
    ax.scatter(r['size_bytes']/1024, r['mae'],s=100,label=r['label'])
    ax.annotate(f"w={r['width']}, d={r['depth']}", (r['size_bytes']/1024,r['mae']), xytext=(5,6),textcoords='offset points', fontsize=9)
ax.set_xlabel('CMS structure memory (KiB)')
ax.set_ylabel('Mean absolute error (counts)')
ax.set_title('Count-Min Sketch: accuracy vs memory')
ax.grid(alpha=.24)
fig.tight_layout(); fig.savefig(OUTPUT_DIR/'cms_tradeoff.png',bbox_inches='tight'); plt.show()

fig, ax = plt.subplots(figsize=(10,4.7))
rows = bloom_results + cms_results
ax.bar(range(len(rows)), [r['throughput_eps']/1000 for r in rows])
ax.set_xticks(range(len(rows)),[r['label'] for r in rows],rotation=45,ha='right',fontsize=9)
ax.set_ylabel('Throughput (thousand events/s)')
ax.set_title('Single-pass processing throughput: same dataset and runtime')
ax.grid(axis='y',alpha=.24)
fig.tight_layout(); fig.savefig(OUTPUT_DIR/'throughput.png',bbox_inches='tight'); plt.show()

print('출력 파일:', ', '.join(p.name for p in sorted(OUTPUT_DIR.iterdir())))
