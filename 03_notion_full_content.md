# Stop Wrestling with Your Agent RL: How Youtu-Agent Achieved Stable, 128-GPU Scaling Without Breaking a Sweat

Training a Large Language Model (LLM) agent to master tool-use via Reinforcement Learning (RL) is often the "holy grail" of modern AI development. However, the road to convergence is usually paved with instability, timeouts, and multi-node errors.

At Tencent Youtu Lab, we tackled these challenges by polishing the Agent Lightning framework. Built upon our modifications, we have created a production-ready solution that allows you to train your customized Youtu-Agent, with agent scaffold, in an end-to-end manner. It not only stabilizes RL training but also enables efficient, large-scale distributed learning across 128 GPUs. If you have struggled with entropy explosions or timeout loops when training agents on agent-lightning, this guide is for you. Here is how we transformed the training pipeline for our Youtu-Agent ecosystem to achieve 40% faster iterations and steady convergence.

## 🚨The Agent RL Dilemma: Scale vs. Stability

We began by attempting to train 7B models on influential, high-complexity tasks like ReTool (Math/Code) and SearchR1 (local search). While using the official Agent Lightning (v0.2.2), we hit two critical walls that will be familiar to many ML engineers:

### 1. The Concurrency Bottleneck

The standard setup struggled to scale. As we increased the number of agent runners, we encountered a "Timeout Nightmare." The nested structure of the framework led to frequent timeouts ranging from the agent instance up to the agl store, making high-concurrency training nearly impossible. Furthermore, the LiteLLM proxy frequently crashed under load with "maximum connections reached" errors.

### 2. The "Entropy Explosion"

Even when the infrastructure held up, the math often didn't. We observed Catastrophic Divergence, where policy entropy would explode after just a few steps. The result? The agent's policy degenerated, producing repetitive, unreadable tokens and failing to call tools correctly.

## 🛠️The Solution: Production-Grade RL

To fix this, we didn't just patch the code; we re-architected the critical paths for production-level stability.

### A. Infrastructure: Maximizing Concurrency

We turned the training backend into a resilient service capable of handling massive throughput.

#### ● Production-Grade Server

The current implementation of `agentlightning/verl/async_server.py` does not build a real FastAPI / Uvicorn server and fails to consider the full OpenAI-compatible responses. In this case, we propose to turn such a minimal async wrapper into a production-grade service with: 1) resilient to port collisions; 2) protected against context length explosions (which cannot be handled properly by the agent framework alone); 3) the configuration for high concurrency; 4) the compatibility with tool-enabled/disabled scenarios; and 5) the heavily instrumented debugging logger.

We replaced the minimal async wrapper with a full FastAPI/Uvicorn implementation. This allows for dynamic port selection (preventing address collisions) and strict concurrency limits to prevent connection overloads. First, we allow selection of a free port at run-time instead of hard-coded one and therefore prevent `address already in use` issue in the ray distributions. Second, we prepare a life-span context manager for the fastapi server which allows ray to restart a new actor if the process is killed. Third, we introduce the full uvicorn configuration which explicitly considers concurrency and timeout issues, avoiding `maximum number of open connections reached` errors under load. This is one of the most frequent problems met during production-level server deployment. Fourth, we modify the `init_engine()` function following the VeRL native implementation, allowing the configs of tool calling (e.g., tool_config_path and tool_parser) to be explicitly set and passed instead of predefined placeholders. Fifth, we pay attention to the overlong problem of rollout under agent framework. We find that the agent scaffold itself has no idea about the currently allowed maximum token length due to the chat template wrapping. In this case, it becomes a natural choice to enforce length check at the chat completion server side. We add the token count to infer the max number of newly generated tokens at each turn, which keeps all training jobs alive without issues like `input longer than model context`. Last but not least, we adopt logger and printing of traceback errors for debugging-friendly purposes.

```python
async def _start_fastapi_server(self):
    @asynccontextmanager
    async def lifespan(app: fastapi.FastAPI):
        print(f"FastAPI listen on {self.address}:{self.port}")
        self.server_ready.set()
        yield
        print("FastAPI shutdown, maybe address already in use, exit process immediately.")
        os._exit(-1)

    app = fastapi.FastAPI(lifespan=lifespan)
    app.router.add_api_route("/v1/chat/completions", self.chat_completion, methods=["POST"])
    self.port = _get_free_port()
    config = uvicorn.Config(
        app,
        host=["::", "0.0.0.0"],
        port=self.port,
        log_level="warning",
        limit_concurrency=int(os.environ.get("UVICORN_LIMIT_CONCURRENCY", 200)),
        backlog=int(os.environ.get("UVICORN_BACKLOG", 2048)),
        timeout_keep_alive=int(os.environ.get("UVICORN_TIMEOUT_KEEP_ALIVE", 30)),
    )
    server = uvicorn.Server(config)
    await server.serve()

async def init_engine(self):
    ...
```

#### ● Hierarchical Timeout Logic

The original setting of timeout value does not consider its hierarchical nature. This would be very tricky as one could "luckily" pass all the timeout limit for small LLMs and infrequent tool calls (or efficient environment) but would "definitely" fail with the increase of number of tool calls, LLM size, and environment latency. Therefore, we propose to set the timeout wisely and allow the retry mechanism work without negative interference.

We implemented a "smart" timeout hierarchy (Agent < Task < LLM) to ensure that long-running tasks in complex environments don't trigger false failures during rollout.

```
# Hierarchy
agent instance -> agent daemon -> rollout generation -> agent lightning server -> liteLLM proxy -> agent runner -> agent lightning client -> agent lightning store

# Timeout Tolerance
AGENT_RUN_TIMEOUT < task_timeout_seconds < llm_timeout_seconds
```

AGENT_RUN_TIMEOUT: the timeout for the total multi-turn trajectory rollout of the agent framework;
task_timeout_seconds: the server side check to decide if a certain task exceeds the time limit and needs to requeue (retry);
llm_timeout_seconds: the agent lightning daemon timeout to control the total time limit of LLM request (rollout config) and lightning server.

#### ● Stream Conversion Middleware

Our preliminary experiments with simply increased runner number show that the LiteLLM proxy is prone to forwarding errors (e.g., `service unavailable error - maximum number of open connections reached`, `proxy_server._handle_llm_api_exception`, and `litellm.BadRequestError`). After inspection, we believe the reliability of LiteLLM (e.g., simple random proxy strategy that might cause load imbalance) is the key. In light of such statement, we propose to: 1) add additional stream conversion middleware that converts streaming requests to non-streaming internally for reliable OpenTelemetry tracing; 2) separate the proxy server and the main application to avoid potential conflicts; 3) introduce logging, error handling, API format compatibility for production-oriented RL.

To fix buggy OpenTelemetry tracing in LiteLLM, we added middleware that converts streaming responses to non-streaming formats internally, ensuring reliable logging without breaking the pipeline. First, we introduce the middleware classes that convert streaming responses to non-streaming ones. We also pay attention to the different API streaming formats and compatibility between pure text contents and tool calls. All the relevant modifications are addressing the LiteLLM's buggy OpenTelemetry tracing with streaming responses. Second, we support different launch modes (e.g., multiprocess, thread, and asyncio) with the enhanced store capability checking. We provide more robust server management and process isolation to avoid the conflicts between event loop and tracer. Third, we improve the robustness of exportation of span to the agl store by adding the `async_pre_call_deployment_hook` to handle missing spans. Last but not least, multiple debugging-oriented modifications are applied for error analysis.

```python
class StreamConversionMiddleware(BaseHTTPMiddleware):
    """Middleware to convert streaming responses to non-streaming responses.
    Useful for backend that only supports non-streaming responses.
    LiteLLM's OpenTelemetry is also buggy with streaming responses.
    The conversion will hopefully bypass the bug.
    """
    ...

class MessageInspectionMiddleware(BaseHTTPMiddleware):
    """Middleware to inspect the request and response bodies.
    It's for debugging purposes.
    Add it via "message_inspection" middleware alias.
    """
    ...

class LightningOpenTelemetry(OpenTelemetry):
    """OpenTelemetry integration that exports spans to the Lightning store.
    Responsibilities:
    * Ensures each request is annotated with a per-attempt sequence id so spans
      are ordered deterministically even with clock skew across nodes.
    * Uses [`LightningSpanExporter`][agentlightning.llm_proxy.LightningSpanExporter]
      to persist spans for analytics and training.
    """
    ...
```

### B. Algorithm: Ensuring Mathematical Correctness

Stability in RL comes from precise alignment between training and inference. We identified and fixed three subtle but deadly sources of instability.

#### ● Eliminating Off-Policy Overfitting

The original trainer shuffled and reordered samples to balance batches. We found this broke trajectory integrity, causing the policy to overfit to old data. We removed these operations to ensure the policy only learns from the current distribution.

The current agent-lightning adopts turn-level RL optimization, meaning that the original multi-turn trajectory of each rollout is split into multiple single-turn samples for policy update. In this case, there exists a severe misalignment and misconception about the hyper-parameters between AgentLightning and the original VeRL.

```
data.train_batch_size # Batch size sampled for one training iteration of different RL algorithms.
actor_rollout_ref.actor.ppo_mini_batch_size # One sample is split into multiple sub-batches with batch_size=ppo_mini_batch_size for PPO updates. The ppo_mini_batch_size is a global num across all workers/gpus
actor_rollout_ref.rollout.n # Number of responses to generate per sample
```

In the VeRL official implementation, the size of `data` batch used for policy update equals to `data.train_batch_size x actor_rollout_ref.rollout.n`. But in AgentLightning, the size of data batch equals to `data.train_batch_size x actor_rollout_ref.rollout.n x num_turns_avg`, where the `num_turns_avg` denotes the equivalent average number of turns per trajectory. In this case, the number of `micro_batches` (`data.train_batch_size x actor_rollout_ref.rollout.n / actor_rollout_ref.actor.ppo_mini_batch_size`) is also increased by a factor of `num_turns_avg`. The increase of policy update iterations introduces severe off-policy issues that the generations from old-policy repetitively shape the latest one.

```python
mini_batches = data.split(self.config.ppo_mini_batch_size)
...
for _ in range(self.config.ppo_epochs):
    for batch_idx, mini_batch in enumerate(mini_batches):
        ...
        self.actor_optimizer.zero_grad()
        for micro_batch in micro_batches:
            ...
            if self.config.use_dynamic_bsz:
                # relative to the dynamic bsz
                loss = policy_loss * loss_scale_factor
            else:
                loss = policy_loss * loss_scale_factor
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
        ...
        grad_norm = self._optimizer_step()
```

Another settings of trauncation and efficiency optimization in the `agentlightning/verl/trainer.py` aggreagate the off-policy and overfitting problem. In the code snippet below, the trainer tries to: 1) truncate the data `batch` to be divisible by the total number of mini_batch_size (and also the gpu mesh size implicitly!) with random index selection; 2) balance the batch across dp ranks to avoid imbalanced assignment of valid tokens (and also with the dynamic batch via ulysses sequence parallel!). Such two operations change the order of samples, trajectories, and turns, meaning that the single-turn samples from the same trajectory or the same sample (prompt input) can occur multiple times during policy update (loss computation and backward). It has two disadvantages: 1) the policy overfits samples with more interaction turns; 2) the policy updated at the t-th iteration has already shifts its generation distribution on the same sample but is forced to repeat imitation of the previous old rollout at t+1, t+2, ... iterations.

```python
# next, round to minibatch size
mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
n_transition = len(batch)
random_indices = list(range(n_transition))
random.shuffle(random_indices)
batch.reorder(torch.tensor(random_indices).type(torch.int32))
n_remained_transition = n_transition // mini_batch_size * mini_batch_size
batch = batch[list(range(n_remained_transition))]
metrics["training/n_triplets_dropped_remainder"] = n_transition - n_remained_transition

# Agent mode note: Change the order of balance batch;
#     1. first calculate advantage
#     2. then drop the samples (too long prompt & floor to ppo minisize)
#     3. balance
# balance the number of valid tokens on each dp rank.
# Note that this breaks the order of data inside the batch.
# Please take care when you implement group based adv computation such as GRPO and rloo
if self.config.trainer.balance_batch:
    self._balance_batch(batch, metrics=metrics)
```

In our modified Youtu agent-lightning, all the uncessary shuffling and reordering operations are removed. We also recommend that the sequence parallel should only be enabled under restricted computing resources (e.g., limited GPU memory to process extremely long sequences) to avoid off-policy and overfitting issues.

#### ● Correcting Bias in Turn-level GRPO

The agent-lightning adopts the default advantage estimation technique from VeRL. However, the VeRL assumes each sample in the `batch` corresponds to one entire trajectory and therefore contributes equally to the advantage estimation. Such calculation does not apply to `batch` of multiple single-turn samples. In this case, each turn would count once and contribute to the total reward of the trajectory, causing the in-group baseline performance estimation biased toward the rewards of trajectories with more interaction turns. Such bias is detrimental to GRPO-like algorithms and causes inefficient or even negative optimization.

```python
# compute advantages, executed on the driver process
norm_adv_by_std_in_grpo = self.config.algorithm.get(
    "norm_adv_by_std_in_grpo", True
)  # GRPO adv normalization factor

batch = compute_advantage(
    batch,
    adv_estimator=self.config.algorithm.adv_estimator,
    gamma=self.config.algorithm.gamma,
    lam=self.config.algorithm.lam,
    num_repeat=self.config.actor_rollout_ref.rollout.n,
    norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
    config=self.config.algorithm,
)
```

We implemented a GiGPO-style fix, counting the reward only once per trajectory to ensure fair and accurate advantage estimation.

```python
def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: str = True,
    compute_mean_std_cross_all_data: bool = True,
    custom_reward_mean_std: dict = {},
):
    scores = token_level_rewards.sum(dim=-1)
    assert(scores.size(0) == response_mask.size(0))
    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        if custom_reward_mean_std == {}:
            for i in range(bsz):
                if (index[i], traj_index[i]) in seen_pairs:
                    continue
                id2score[index[i]].append(scores[i])
                if not compute_mean_std_cross_all_data:
                    seen_pairs.add((index[i], traj_index[i]))
        ...
```

#### ● Filtering "Void" and "Unexpected" Tool-call Turns

During the rollout process, we find that both the void-turn and the unexpected tool call turns are the underlying reason why RL fails quickly. The void-turn refers to the scenario that the agent does not call any tool in a turn and the trajectory ends abruptly. The unexpected tool call turn refers to the situation where the agent continues to generate texts (e.g., hallucinated tool response or repetitive bad tokens) after tool calls. The post-processing (e.g., tool parsing) of such interleaved tool-calls (wrapped by special tokens) and pure texts often differ from backend to backend. Both the two kinds of turns imply that a lot of illegible, repetitive, and unreadable tokens are present in the rollout generation. Either encouragement (if the outcome answer is correct) or punishment (if the outcome answer is wrong) of such tokens would inevitably cause unstable RL training.

t-th turn | t+1-th turn

Another interesting finding with the interleaved tool-call and text generation (as shown above) is that context of the current turn (prompt input) might not include the full response (LLM output) from the previous turn. For example, the unexpected tool-call behavior with hallucinated, interleaved tool response texts (see the t-th turn output above) is corrected by the agent framework in the t+1-th turn input where only the valid tool call contents are kept. Thereafter, it allows the LLM to continue generation properly and gets rewarded for the delivered answer. Such mismatched input-output context might cause rewarding of those void-turn and unexpected turn behaviors, and therefore does harm to RL training.

We added a daemon-level filter to automatically remove these unstable samples, ensuring the model isn't rewarded for generating garbage. Since there alway exists a possibility of sampling low-probability tokens (e.g., illegible and reptitive patterns), we choose to filter out those turn-level samples with such behaviors in `agentlightning/verl/daemon.py`. In addition, we remove the trajectories that only contain one valid interaction turn after such filtering. Furthermore, we allow various tool-call ending conditions of either eos token (e.g., <|im_end|>) or padding token (e.g., <endoftext>) to prevent over-filtering.

```python
trace_list_valid = []
for trace_list_item in trace_list:
    response_ids = trace_list_item["response_ids"]
    content_wo_tool_calls, tool_calls = asyncio.run(self.tool_parser.extract_tool_calls(response_ids))
    if len(tool_calls):
        is_valid = False
        for toolcall_candidate_token_last2 in self.toolcall_candidate_token_last2_list:
            if len(response_ids) > 2 and (response_ids[-2] == toolcall_candidate_token_last2[0]) and (response_ids[-1] == toolcall_candidate_token_last2[1]):
                trace_list_valid.append(trace_list_item)
                is_valid = True
                break
        if not is_valid:
            response_text = self.tokenizer.decode(response_ids)
            print(f"Warning: Invalid response_id (w/ tool calls) found for training rollout: {response_text}")
            continue
    else:
        trace_list_valid.append(trace_list_item)

if len(trace_list_valid) <= 1:
    trace_list_valid = []
```

#### ● Aligning Parameter-Passing and Metric Statistics with VeRL

The current VeRL allows multiple hyper-parameter passing such as kwargs defined in the `actor_rollout_ref.rollout` config. However, these rollout configurations are not properly passed into the agent framework which causes misaligned behaviors between training and inference. In addition, statistic metrics of training and validation are not unified, which causes inconvenience of monitoring the RL dynamics.

We follow the original VeRL and modify the agent lightning for full parameter passing. Specifically, the hyper-parameters used for rollout are added into the `agentlightning/verl/trainer.py`. We also unify the training/validation logics defined in `agentlightning/verl/daemon.py`, and added `get_val_data_batch` processing function in line with `get_train_data_batch`.

```python
val_kwargs = self.config.actor_rollout_ref.rollout.get("val_kwargs", {})
val_information = {
    "model": model,
    "temperature": val_kwargs.get("temperature", 0.0),
    "top_p": val_kwargs.get("top_p", 1.0),
    "max_turns": self.config.actor_rollout_ref.rollout.multi_turn.max_assistant_turns,
    "format": self.config.actor_rollout_ref.rollout.multi_turn.format,
}
val_rollout_n = val_kwargs.get("n", 1)

self.agent_mode_daemon = AgentModeDaemon(
    self.config.agentlightning.port,
    self.config.actor_rollout_ref.rollout.n,
    train_information={
        "model": model,
        "temperature": self.config.actor_rollout_ref.rollout.temperature,
        "top_p": self.config.actor_rollout_ref.rollout.top_p,
        "max_turns": self.config.actor_rollout_ref.rollout.multi_turn.max_assistant_turns,
        "format": self.config.actor_rollout_ref.rollout.multi_turn.format,
    },
    val_information=val_information,
    val_rollout_n=val_rollout_n,
    tokenizer=self.tokenizer,
    mini_batch_size=self.config.actor_rollout_ref.actor.ppo_mini_batch_size,
    pad_token_id=self.tokenizer.pad_token_id,
    mode="v1" if self.store is not None else "v0",
    store=self.store,
    llm_proxy=self.llm_proxy,
    adapter=self.adapter,
)
```

## 📈The Results: 40% Faster & Rock-Solid Stability

The impact of these changes was immediate and measurable.

### 1. Speed and Scale

By resolving the concurrency bottlenecks, we decreased the time-per-iteration step by approximately 40%, enabling us to scale verification up to 128 GPUs without timeout issues.

### 2. Verified Convergence

Most importantly, the "entropy explosion" is gone. As shown below, the Youtu-Agent training curve remains smooth and stable, while the baseline quickly diverges.

**ReTool**
AIME 24 accuracy improved from 0.10 to 0.45 (step 460).

**SearchR1**
- TriviaQA accuracy climbed from 0.37 to 0.54 (step 200).
- PopQA accuracy climbed from 0.16 to 0.35 (step 200).
- NQ accuracy climbed from 0.24 to 0.45 (step 200).
- MuSiQue accuracy climbed from 0.06 to 0.14 (step 200).
- HotpotQA accuracy climbed from 0.21 to 0.38 (step 200).
- Bamboogle accuracy climbed from 0.23 to 0.36 (step 200).
- 2wiki accuracy climbed from 0.22 to 0.32 (step 200).

## Try It Yourself

You no longer have to struggle with your stable RL scaling of agents. The Youtu-Agent framework provides a "plug-and-play" environment where the RL backend and Agent scaffold are perfectly aligned.

We have open-sourced the recipe. Ready to train your customized agent with ease?

👉 Get the Code:
GitHub - TencentCloudADP/youtu-agent at rl/agl

👉 See the Agent Lightning Fork:
GitHub - microsoft/agent-lightning at contrib/youtu-agent-lightning

## Reference

[1] Tencent Youtu Lab (2025). Youtu-agent: A Simple yet Powerful Agent Framework. https://github.com/TencentCloudADP/youtu-agent.

[2] Luo, X., Zhang, Y., He, Z., Wang, Z., Zhao, S., Li, D., ... & Yang, Y. (2025). Agent lightning: Train any ai agents with reinforcement learning. arXiv preprint arXiv:2508.03680.

[3] Feng, J., Huang, S., Qu, X., Zhang, G., Qin, Y., Zhong, B., ... & Zhong, W. (2025). Retool: Reinforcement learning for strategic tool use in llms. arXiv preprint arXiv:2504.11536.

[4] Jin, B., Zeng, H., Yue, Z., Yoon, J., Arik, S., Wang, D., ... & Han, J. (2025). Search-r1: Training llms to reason and leverage search engines with reinforcement learning. arXiv preprint arXiv:2503.09516.

[5] Feng, L., Xue, Z., Liu, T., & An, B. (2025). Group-in-group policy optimization for llm agent training. arXiv preprint arXiv:2505.10978.

[6] Xue, Z., Zheng, L., Liu, Q., Li, Y., Zheng, X., Ma, Z., & An, B. (2025). Simpletir: End-to-end reinforcement learning for multi-turn tool-integrated reasoning. arXiv preprint arXiv:2509.02479.
