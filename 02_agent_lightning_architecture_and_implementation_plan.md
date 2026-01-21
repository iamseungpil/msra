# Void Turn Filtering 구현 계획서

## 1. 프로젝트 개요

### 1.1 목표

Agent-Lightning 프레임워크에 **Void Turn Filtering** 기능을 구현하여 RL 훈련 안정성을 향상시킵니다.

### 1.2 배경

Tencent Youtu Lab의 연구에 따르면, 에이전트 RL 훈련 시 다음과 같은 문제가 발생합니다:

- **Void Turn**: 에이전트가 tool을 호출하지 않고 빈 응답을 생성하는 턴
- **Unexpected Tool Call Turn**: tool call 후에도 계속 텍스트를 생성하는 턴 (hallucinated tool response, repetitive bad tokens)

이러한 턴들은 학습 신호의 품질을 저하시키고 **"Entropy Explosion"** 현상을 유발합니다. 필터링을 통해 이 문제를 해결할 수 있습니다.

### 1.3 참고 자료

- [Youtu-Agent 블로그](https://spotted-coconut-df8.notion.site/Stop-Wrestling-with-Your-Agent-RL-How-Youtu-Agent-Achieved-Stable-128-GPU-Scaling-Without-Breaking-2ca5e8f089ba80539a98c582b65e0233)
- Youtu-Agent GitHub: `TencentCloudADP/youtu-agent` (rl/agl 브랜치)
- Agent-Lightning Fork: `microsoft/agent-lightning` (contrib/youtu-agent-lightning 브랜치)

---

## 2. Youtu-Agent 팀의 전체 수정 범위

### 2.1 실제 수정된 파일 목록 (코드 기반)

`upstream/contrib/youtu-agent-lightning` 브랜치와 `upstream/main` 브랜치를 비교한 결과:

| 파일 | 변경량 | 주요 내용 |
|------|--------|----------|
| `daemon.py` | +826줄 | **Void/Unexpected Tool Call 필터링**, val 설정 추가 |
| `trainer.py` | +464줄 | compute_advantage 재정의, shuffling 제거 |
| `core_algos.py` | +1129줄 (신규) | GiGPO-style GRPO advantage 계산 |
| `async_server.py` | +169줄 | Production-grade FastAPI 서버 |

### 2.2 수정 내용 분류

#### Infrastructure 수정
| 수정 | 파일 | 내용 |
|------|------|------|
| Production-Grade Server | `async_server.py` | FastAPI/Uvicorn, 동적 포트, concurrency 설정 |
| Hierarchical Timeout | 설정 | AGENT_RUN_TIMEOUT < task_timeout < llm_timeout |

#### Algorithm 수정
| 수정 | 파일 | 내용 |
|------|------|------|
| Off-Policy Overfitting 제거 | `trainer.py` | shuffling/reordering 제거 |
| Turn-level GRPO Bias 수정 | `trainer.py`, `core_algos.py` | GiGPO-style advantage 계산 |
| **Void/Unexpected Tool Call 필터링** | `daemon.py` | **← 과제 요구사항** |
| Parameter Passing 정렬 | `trainer.py`, `daemon.py` | val_kwargs 전달 |

### 2.3 과제 범위

인터뷰 과제:
> "Filtering "Void" and "Unexpected" Tool-call Turns" can be helpful.

**과제 범위는 Void/Unexpected Tool Call 필터링 기능만 해당됩니다.** 다른 수정 사항(Off-policy, GRPO fix, Production 서버)은 별도 기능입니다.

---

## 3. Void Turn / Unexpected Tool Call 상세

### 3.1 정의

#### Void Turn
LLM 호출이 발생했으나 유효한 학습 신호를 제공하지 못하는 턴:
- response token이 비어 있거나 매우 짧은 경우
- tool call 없이 trajectory가 갑자기 종료되는 경우

#### Unexpected Tool Call Turn
tool call 후 비정상적인 생성이 발생하는 턴:
- tool call 후 eos token 없이 계속 텍스트 생성
- hallucinated tool response 생성
- repetitive bad token 생성 (illegible, unreadable)

### 3.2 발생 시점 및 예시

#### 정상 케이스
```
User: 3 + 5 = ?
Agent Turn 1: <tool_call>calculator(3, 5, "add")</tool_call><|im_end|>
              ↑ tool call 후 정상적으로 종료
Tool Result: 8
Agent Turn 2: The answer is 8.<|im_end|>
```

#### Void Turn 케이스
```
User: 3 + 5 = ?
Agent Turn 1: (빈 응답 또는 매우 짧은 응답)  ← Void Turn
              trajectory 갑자기 종료
```

#### Unexpected Tool Call 케이스
```
User: 3 + 5 = ?
Agent Turn 1: <tool_call>calculator(3, 5, "add")</tool_call>The result is 8...blah blah
              ↑ tool call 후에도 계속 텍스트 생성 (hallucinated tool response)
```

### 3.3 왜 문제인가? (RL 관점)

#### 노이즈 증폭
의미 없는 행동에도 reward가 할당되어 학습 신호의 신호 대 잡음비(SNR)가 낮아집니다.

#### 분포 왜곡
비정상적 행동이 훈련 분포에 포함되면, 정책이 이러한 패턴을 학습할 수 있습니다.

#### Entropy 불안정
반복적인 무의미한 행동은 정책의 entropy를 불안정하게 만들어 **"Entropy Explosion"** 현상을 유발합니다.

#### Context Mismatch 문제 (03번 문서 핵심 발견)
> "The context of the current turn (prompt input) might not include the full response (LLM output) from the previous turn."

t번째 턴에서 unexpected tool call이 발생해도, agent framework가 t+1번째 턴에서 이를 수정합니다. 결과적으로 잘못된 행동이 보상을 받을 수 있습니다.

---

## 4. 구현 상세

### 4.1 Youtu-Agent 팀의 실제 구현 (코드 기반)

#### Tool Parser 및 Ending Token 설정

```python
# daemon.py __init__에 추가된 코드
self.tool_parser = ToolParser.get_tool_parser(toolcall_format, tokenizer)

# 유효한 tool call ending token 목록 생성
# 예: [</tool_call><|im_end|>] 또는 [</tool_call><|endoftext|>]
toolcall_candidate_token_last2_list = [toolcall_example_chat_template_token_last2]
if toolcall_example_chat_template_token_last2[-1] != eos_token_id:
    toolcall_candidate_token_last2_list.append([..., eos_token_id])
if toolcall_example_chat_template_token_last2[-1] != pad_token_id:
    toolcall_candidate_token_last2_list.append([..., pad_token_id])
self.toolcall_candidate_token_last2_list = toolcall_candidate_token_last2_list
```

#### 필터링 로직 (get_train_data_batch 내부)

```python
trace_list_valid = []
for trace_list_item in trace_list:
    response_ids = trace_list_item["response_ids"]

    # 1. tool call 추출
    content_wo_tool_calls, tool_calls = asyncio.run(
        self.tool_parser.extract_tool_calls(response_ids)
    )

    if len(tool_calls):
        # 2. tool call이 있는 경우: 마지막 2개 토큰이 유효한 ending token인지 확인
        is_valid = False
        for toolcall_candidate_token_last2 in self.toolcall_candidate_token_last2_list:
            if len(response_ids) > 2 and \
               (response_ids[-2] == toolcall_candidate_token_last2[0]) and \
               (response_ids[-1] == toolcall_candidate_token_last2[1]):
                trace_list_valid.append(trace_list_item)
                is_valid = True
                break

        if not is_valid:
            # Unexpected Tool Call Turn → 필터링
            response_text = self.tokenizer.decode(response_ids)
            print(f"Warning: Invalid response_id (w/ tool calls) found: {response_text}")
            continue
    else:
        # 3. tool call이 없는 경우: 그대로 valid
        trace_list_valid.append(trace_list_item)

# 4. 필터링 후 valid turn이 1개 이하면 전체 trajectory 제거
if len(trace_list_valid) <= 1:
    trace_list_valid = []

trace_list = trace_list_valid
```

### 4.2 🔴 문서 vs 실제 구현 차이점

#### 문서 (03_notion_full_content.md)에서 설명한 내용

| 문제 유형 | 문서 설명 |
|----------|----------|
| **Void Turn** | "에이전트가 tool을 호출하지 않고 trajectory가 갑자기 끝나는 경우" |
| **Unexpected Tool Call Turn** | "tool call 후 계속 텍스트를 생성 (hallucinated tool response, repetitive bad tokens)" |

#### 실제 구현 (contrib/youtu-agent-lightning 브랜치)

```python
if len(tool_calls):  # tool call이 있는 경우만 검증
    # ... ending token 검증 ...
    if not is_valid:
        continue  # 필터링
else:
    trace_list_valid.append(trace_list_item)  # tool call 없으면 그대로 valid ⚠️
```

#### 차이점 요약

| 항목 | 문서 설명 | 실제 구현 | 비고 |
|------|----------|----------|------|
| **Void Turn 필터링** | ✅ 언급됨 | ❌ **미구현** | `else:` 블록에서 그냥 valid 처리 |
| **Unexpected Tool Call 필터링** | ✅ 언급됨 | ✅ 구현됨 | ending token 검증 |
| **Trajectory 제거** | ✅ 언급됨 | ✅ 구현됨 | `len(trace_list_valid) <= 1` |

#### 분석

**Void Turn이 구현되지 않은 이유 (추측):**

1. **정의의 모호성**: "tool call 없이 갑자기 끝나는" 것을 어떻게 판별할지 명확하지 않음
2. **정상 동작과의 구분**: 마지막 턴에서 tool call 없이 최종 답변만 하는 것은 정상적인 동작
3. **구현 복잡도**: trajectory의 "갑자기 끝남"을 판단하려면 추가 로직 필요

**인터뷰 과제 시사점:**

- 문서에서는 Void Turn도 필터링한다고 했지만, 실제 구현은 Unexpected Tool Call만 처리
- 과제에서 Void Turn 필터링까지 구현할지는 선택 사항
- 최소한 **Unexpected Tool Call 필터링 + config 파라미터**는 필수

### 4.3 수정할 파일

| 파일 | 수정 내용 | 필수 여부 |
|------|----------|----------|
| `agentlightning/verl/daemon.py` | Void/Unexpected 필터링 로직 | ✅ 필수 |
| `agentlightning/verl/config.yaml` | 필터링 ON/OFF 설정 파라미터 | ✅ 필수 |
| `examples/calc_x/train_calc_agent.py` | CLI 옵션 추가 | ✅ 필수 |

### 4.4 구현 로직

#### daemon.py 수정

**위치**: `get_train_data_batch()` 메서드, trace_list 생성 직후 (라인 837-851 부근)

**추가할 코드**:

```python
# 기존 코드
trace_list = [
    {
        "prompt_ids": t.prompt.get("token_ids", []),
        "response_ids": t.response.get("token_ids", []),
        "image_urls": t.prompt.get("image_urls", []),
    }
    for t in rollout.triplets
]

# ========== 추가: Void/Unexpected Tool Call 필터링 ==========
if self.trace_aggregator.get("filter_unexpected_tool_calls", False):
    trace_list = self._filter_invalid_turns(trace_list)

    # 필터링 후 valid turn이 1개 이하면 전체 trajectory 제거
    if len(trace_list) <= 1:
        print(f"Warning: Trajectory has {len(trace_list)} valid turns after filtering, skipping.")
        finished_id_to_final_reward[rollout_id] = final_reward
        continue
```

**새로운 메서드 추가**:

```python
def _filter_invalid_turns(self, trace_list: List[Dict]) -> List[Dict]:
    """Filter void turns and unexpected tool call turns.

    Youtu-Agent 팀의 구현을 참고하여 구현.
    - tool call이 있는 경우: 마지막 토큰이 유효한 ending token인지 확인
    - tool call이 없는 경우: 그대로 valid
    """
    trace_list_valid = []
    n_filtered = 0

    for trace in trace_list:
        response_ids = trace["response_ids"]

        # tool call 추출
        content_wo_tool_calls, tool_calls = asyncio.run(
            self.tool_parser.extract_tool_calls(response_ids)
        )

        if len(tool_calls):
            # tool call이 있는 경우: ending token 검증
            is_valid = False
            for ending_tokens in self.toolcall_candidate_token_last2_list:
                if len(response_ids) > 2 and \
                   response_ids[-2] == ending_tokens[0] and \
                   response_ids[-1] == ending_tokens[1]:
                    is_valid = True
                    break

            if is_valid:
                trace_list_valid.append(trace)
            else:
                n_filtered += 1
                response_text = self.tokenizer.decode(response_ids)
                print(f"Warning: Filtered unexpected tool call turn: {response_text[:100]}...")
        else:
            # tool call이 없는 경우: 그대로 valid
            trace_list_valid.append(trace)

    if n_filtered > 0:
        print(f"Filtered {n_filtered} unexpected tool call turns")

    return trace_list_valid
```

#### config.yaml 수정

```yaml
agentlightning:
  port: 9999
  trace_aggregator:
    level: transition
    # 기존 설정...

    # Void/Unexpected Tool Call Filtering 설정 (NEW)
    filter_unexpected_tool_calls: false
```

#### train_calc_agent.py 수정

**CLI 옵션 추가**:

```python
parser.add_argument(
    "--filter-unexpected-tool-calls",
    action="store_true",
    help="Enable unexpected tool call filtering during training.",
)
```

**config 전달 로직**:

```python
if filter_unexpected_tool_calls:
    config["agentlightning"] = config.get("agentlightning", {})
    config["agentlightning"]["trace_aggregator"] = config["agentlightning"].get("trace_aggregator", {})
    config["agentlightning"]["trace_aggregator"]["filter_unexpected_tool_calls"] = True
```

---

## 5. 실험 설계

### 5.1 실험 환경

| 항목 | 설정 | 이유 |
|------|------|------|
| **모델** | Qwen/Qwen2.5-1.5B-Instruct | calc_x 기본 모델, 빠른 실험 가능 |
| **태스크** | calc_x (MCP Calculator) | Tool calling 포함 멀티턴 상호작용 |
| **데이터셋** | calc_x/data/ 내장 데이터 | train.parquet, test.parquet |
| **알고리즘** | GRPO | calc_x 기본 설정 |

### 5.2 실험군/대조군 구성

calc_x 태스크는 MCP Calculator tool을 사용하여 사칙연산 문제를 해결하는 에이전트입니다. 에이전트는 여러 턴에 걸쳐 tool을 호출하며, 이 과정에서 unexpected tool call이 발생할 수 있습니다.

| 그룹 | filter_unexpected_tool_calls | 목적 |
|------|------------------------------|------|
| **대조군 (Baseline)** | false | 현재 Agent-Lightning 동작 기준선 |
| **실험군 (Filtered)** | true | 필터링 효과 측정 |

두 그룹의 유일한 차이점은 필터링 활성화 여부입니다. 다른 모든 하이퍼파라미터는 동일하게 유지합니다.

### 5.3 측정 지표

#### 성능 지표
- **Validation accuracy 곡선**: 각 step별 정확도 변화
- **수렴 속도**: 특정 정확도 도달까지 필요한 step 수

#### 안정성 지표
- **Policy Entropy 곡선**: explosion 발생 여부 확인
- **KL divergence**: policy 변화 안정성
- **Gradient norm**: 학습 안정성

#### 필터링 통계 (보너스)
- 필터링된 unexpected tool call turn 수
- 전체 대비 필터링 비율 (filter_ratio)
- Step별 필터링 비율 추이

### 5.4 실험 환경 설정

#### 요구사항
- **하드웨어**: 최소 1개의 40GB GPU가 있는 단일 노드
- **소프트웨어**:
  - Python 3.10+
  - PyTorch + CUDA
  - VERL >= 0.6.0, vLLM
  - uv 패키지 매니저
  - MCP calculator server

#### 환경 설정

```bash
# 1. Agent-Lightning 디렉토리로 이동
cd /path/to/agent-lightning

# 2. 의존성 설치 (GPU 환경)
uv sync --group dev --group torch-gpu-stable --group openai-agents

# 3. calc_x 예제 디렉토리로 이동
cd examples/calc_x

# 4. 데이터셋 압축 해제 (이미 존재하면 생략)
unzip data/calc-x-data.zip -d data

# 5. Ray 시작 (분산 학습용)
bash ../../scripts/restart_ray.sh
```

### 5.5 실험 실행 방법

#### 대조군 실행 (필터링 OFF - Baseline)

```bash
# 기본 학습 실행
python train_calc_agent.py \
    --train-file data/train.parquet \
    --val-file data/test.parquet

# CI 모드로 빠른 테스트 (1 epoch, 20 steps)
python train_calc_agent.py --ci \
    --train-file data/train.parquet \
    --val-file data/test.parquet
```

#### 실험군 실행 (필터링 ON - 구현 후)

```bash
python train_calc_agent.py \
    --train-file data/train.parquet \
    --val-file data/test.parquet \
    --filter-unexpected-tool-calls
```

#### Weights & Biases 로깅 (선택사항)

```bash
# W&B API 키 설정 후 Ray 재시작
export WANDB_API_KEY=your_api_key
bash ../../scripts/restart_ray.sh

# 학습 실행 (자동으로 wandb에 로깅)
python train_calc_agent.py --train-file data/train.parquet --val-file data/test.parquet
```

### 5.6 디버깅 및 테스트

```bash
# MCP Calculator 연동 테스트
python tests/test_mcp_calculator.py

# 에이전트 단독 실행 테스트 (OpenAI API 필요)
export OPENAI_API_KEY=your_api_key
python calc_agent.py
```

### 5.7 예상 결과

Youtu-Agent 팀의 ReTool/SearchR1 실험 결과를 참고하면:

- **안정성 향상**: Entropy explosion 감소, 더 안정적인 수렴 곡선
- **성능 유지/향상**: 기준선 대비 동등하거나 소폭 향상된 정확도
- **훈련 효율**: 유효하지 않은 샘플 제거로 학습 신호 품질 향상

calc_x는 ReTool보다 단순한 태스크이므로 차이가 작을 수 있지만, 필터링 기능의 작동 여부는 확인할 수 있습니다.

---

## 6. 보너스: 필터링 설계 이해 문서

### 6.1 이론적 배경

#### RL에서 Void/Unexpected Turn이 문제인 이유

강화학습에서 정책 그래디언트는 경험에서 계산된 advantage를 기반으로 업데이트됩니다. Void turn이나 unexpected tool call은 다음 문제를 야기합니다:

1. **Advantage 추정 오염**: 의미 없는 행동에 reward가 할당되어 advantage 추정이 부정확해집니다.
2. **분포 왜곡**: 비정상적 행동이 훈련 분포에 포함되면 정책이 이를 학습합니다.
3. **Entropy 불안정**: 반복적인 무의미한 행동은 entropy를 불안정하게 만듭니다.

#### 필터링의 효과

- **Advantage 추정 정확도 향상**: 유효한 턴만 사용하므로 각 행동의 실제 가치를 더 정확히 추정합니다.
- **샘플 효율성 트레이드오프**: 필터링된 샘플만큼 훈련 데이터가 줄어들지만, 남은 샘플의 품질이 향상됩니다.
- **Policy collapse 방지**: 퇴화된 패턴 학습을 방지하여 정책이 다양한 유효 행동을 유지합니다.

### 6.2 필터링된 턴과 최종 성능 간의 관계

#### 필요한 지표/그래프

| 지표/그래프 | 설명 | 목적 |
|------------|------|------|
| **Validation Accuracy 곡선** | step별 정확도 (대조군 vs 실험군) | 성능 향상/저하 확인 |
| **필터링 비율 vs 최종 정확도** | scatter plot | 상관관계 분석 |
| **Step별 필터링 비율 추이** | 훈련 진행에 따른 변화 | 정책 개선 여부 확인 |

#### 예상 분석

- 필터링 비율이 높은 초기에는 유효 샘플 수 감소로 학습이 느릴 수 있음
- 훈련이 진행됨에 따라 필터링 비율이 감소하면 정책이 개선되고 있음을 의미
- 최종 성능은 기준선 대비 동등하거나 향상될 것으로 예상

### 6.3 학습 행동 변화 분석

#### 필요한 지표/그래프

| 지표/그래프 | 설명 | 목적 |
|------------|------|------|
| **Policy Entropy 곡선** | step별 entropy (대조군 vs 실험군) | Entropy explosion 방지 효과 |
| **KL Divergence 곡선** | step별 KL divergence | Policy 변화 안정성 |
| **Gradient Norm 곡선** | step별 gradient norm | 학습 안정성 |
| **Advantage 분포** | 필터링 전/후 advantage 값 분포 | 학습 신호 품질 |

#### 예상 분석

- **Entropy**: 대조군에서 explosion 발생 시, 실험군에서 안정적 유지
- **KL Divergence**: 실험군에서 더 안정적인 곡선
- **Gradient Norm**: 실험군에서 스파이크 감소

---

## 7. 보너스: 대안적 접근법

Void turn을 단순히 필터링하는 것 외에 다음과 같은 대안적 접근도 고려할 수 있습니다:

### 7.1 Weighted Training

필터링 대신 invalid turn에 낮은 가중치를 부여합니다. 완전히 제거하지 않으면서도 영향을 줄일 수 있습니다.

```python
turn_weight = 1.0 if is_valid_turn else 0.1
advantage *= turn_weight
```

**장점**: 모든 데이터 활용, 점진적 조절 가능
**단점**: 가중치 하이퍼파라미터 튜닝 필요

### 7.2 Curriculum Learning

초기에는 필터링을 강하게 적용하고, 훈련이 진행됨에 따라 점진적으로 완화합니다.

```python
filter_threshold = max(0.0, 1.0 - step / warmup_steps)
```

**장점**: 정책이 안정화된 후 더 다양한 경험에서 학습
**단점**: warmup_steps 튜닝 필요

### 7.3 Auxiliary Loss

Invalid turn 발생 자체를 줄이도록 보조 손실(auxiliary loss)을 추가합니다.

```python
total_loss = policy_loss + lambda * tool_call_format_loss
```

**장점**: 근본적인 문제 해결
**단점**: 구현 복잡도 증가, 추가 하이퍼파라미터

---

## 8. 체크리스트

### 필수 구현
- [ ] `daemon.py`에 `_filter_invalid_turns()` 메서드 추가
- [ ] `daemon.py`의 `__init__`에 tool_parser, toolcall_candidate_token_last2_list 설정
- [ ] `daemon.py`의 `get_train_data_batch()`에 필터링 로직 적용
- [ ] `config.yaml`에 `filter_unexpected_tool_calls` 파라미터 추가
- [ ] `train_calc_agent.py`에 `--filter-unexpected-tool-calls` CLI 옵션 추가

### 실험
- [ ] 대조군 실험 실행 및 결과 기록
- [ ] 실험군 실험 실행 및 결과 기록
- [ ] 성능 곡선 비교 그래프 생성

### 보너스
- [ ] 필터링 메트릭 로깅 구현 (필터링된 턴 수)
- [ ] Step별 필터링 비율 추이 그래프
- [ ] Policy Entropy/KL/Gradient Norm 곡선 비교

### PR 제출
- [ ] 코드 변경 사항 커밋
- [ ] 실험 결과 (성능 곡선) 첨부
- [ ] PR 설명 작성
