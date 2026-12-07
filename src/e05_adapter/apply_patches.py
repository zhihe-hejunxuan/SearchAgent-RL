"""Monkeypatch verl-agent when ``E05_ADAPTER_CONFIG`` is set.

Importing this module is a no-op unless that environment variable points at
the adapter JSON. Non-E05 runs that never import it are unchanged. Ray workers
must import it themselves (see ``verl.trainer.main_ppo.TaskRunner.run``).
"""

from e05_adapter.config import adapter_enabled

_APPLIED = False
_PLACEHOLDER = "<e05_raw_prompt_placeholder>"


def apply():
    global _APPLIED
    if _APPLIED or not adapter_enabled():
        return False
    _patch_passages()
    _patch_search_env()
    _patch_environment_manager()
    _patch_trajectory_collector()
    _APPLIED = True
    return True


def _cfg():
    from e05_adapter.config import load_config
    return load_config()


def _pad_id(tokenizer):
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    return pad_id


def _as_messages(raw):
    import numpy as np
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if isinstance(raw, dict):
        return [raw]
    return list(raw)


def _truncate_obs_text(text, tokenizer, max_obs):
    if not text or tokenizer is None or max_obs is None or int(max_obs) <= 0:
        return text or ""
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if int(ids.numel()) <= int(max_obs):
        return text
    return tokenizer.decode(ids[: int(max_obs)], skip_special_tokens=False)


def _patch_passages():
    import agent_system.environments.env_package.search.third_party.skyrl_gym.tools.search as search_mod
    from e05_adapter.actions import passages_to_search_r1_string, unwrap_search_tool_output

    if getattr(search_mod, "_e05_passages_patched", False):
        return
    original = search_mod._passages2string

    def _passages2string(retrieval_result):
        cfg = _cfg() if adapter_enabled() else {}
        if adapter_enabled() and cfg.get("search_r1_passage_format", True):
            return passages_to_search_r1_string(retrieval_result)
        return original(retrieval_result)

    search_mod._passages2string = _passages2string
    original_execute = search_mod.SearchToolGroup.execute_tool

    def execute_tool(self, name, *args, **kwargs):
        output = original_execute(self, name, *args, **kwargs)
        if not adapter_enabled() or name != "search" or not isinstance(output, str):
            return output
        return unwrap_search_tool_output(output)

    search_mod.SearchToolGroup.execute_tool = execute_tool
    search_mod._e05_passages_patched = True


def _ground_truth_dict(ground_truth):
    if isinstance(ground_truth, dict) and "target" in ground_truth:
        return ground_truth
    if isinstance(ground_truth, dict) and "ground_truth" in ground_truth:
        inner = ground_truth["ground_truth"]
        if isinstance(inner, dict) and "target" in inner:
            return inner
    return {"target": ground_truth}


def _patch_search_env():
    from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.base_text_env import (
        BaseTextEnv,
        BaseTextEnvStepOutput,
    )
    from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv
    import agent_system.environments.env_package.search.envs as mp_mod
    from e05_adapter.actions import parse_action, wrap_information
    from e05_adapter.qa_em import compute_score_em
    from e05_adapter.runtime import runtime

    if getattr(SearchEnv.step, "_e05_patched", False):
        return

    original_reset = SearchEnv.reset
    original_step = SearchEnv.step
    original_sync_reset = mp_mod.SearchMultiProcessEnv._sync_reset
    original_sync_step = mp_mod.SearchMultiProcessEnv._sync_step
    original_mp_step = mp_mod.SearchMultiProcessEnv.step
    original_mp_reset = mp_mod.SearchMultiProcessEnv.reset

    def reset(self, extras=None):
        extras = extras or {}
        original_reset(self, extras)
        if adapter_enabled():
            self.initial_prompt_text = extras.get("initial_prompt_text") or ""
            self._e05_use_qa_em = True

    def _score(self):
        chat = "".join(item.get("content", "") for item in self.chat_history)
        solution = (getattr(self, "initial_prompt_text", "") or "") + chat
        return float(compute_score_em(solution, _ground_truth_dict(self.ground_truth)))

    def _search_passages(self, content, do_search):
        if not do_search:
            return ""
        query = "" if content is None else str(content).strip()
        try:
            raw = BaseTextEnv._execute_tool(self, "SearchToolGroup", "search", [query])
        except Exception as exc:
            return f"Search error: {exc}"
        return "" if raw is None else str(raw)

    def step(self, action, do_search=True, force_terminal=False):
        if not adapter_enabled():
            return original_step(self, action)
        if self.done:
            return BaseTextEnvStepOutput(
                observations=[],
                reward=0.0,
                done=True,
                metadata={
                    "data_source": self.data_source,
                    "tool_calling": False,
                    "is_action_valid": True,
                    "won": False,
                },
                postprocessed_action=action,
            )
        self.turns += 1
        self.chat_history.append({"role": "assistant", "content": action})
        kind, content = parse_action(action)
        cfg = _cfg()
        feedback = cfg["invalid_action_feedback"]
        info_template = cfg["information_wrap"]
        max_obs = int(cfg["max_obs_length"])
        observation = ""
        tool_calling = False
        valid = True
        if kind == "answer":
            self.done = True
        elif kind == "search":
            passages = _search_passages(self, content, do_search=do_search)
            observation = wrap_information(passages, info_template)
            observation = _truncate_obs_text(observation, runtime.tokenizer, max_obs)
            self.chat_history.append({"role": "user", "content": observation})
            tool_calling = bool(do_search)
            if force_terminal:
                self.done = True
        else:
            observation = feedback
            observation = _truncate_obs_text(observation, runtime.tokenizer, max_obs)
            self.chat_history.append({"role": "user", "content": observation})
            valid = False
            if force_terminal:
                self.done = True
        reward = _score(self) if self.done else 0.0
        metadata = {
            "data_source": self.data_source,
            "tool_calling": tool_calling,
            "is_action_valid": valid,
            "won": bool(self.done and reward >= 1.0),
            "e05_action": kind or "invalid",
        }
        if kind == "search":
            metadata.update({"tool_group": "SearchToolGroup", "tool_name": "search", "tool_input": content})
        observations = []
        if observation and not (kind == "answer"):
            observations = [{"role": "user", "content": observation}]
        return BaseTextEnvStepOutput(
            observations=observations,
            reward=reward,
            done=self.done,
            metadata=metadata,
            postprocessed_action=action,
        )

    def _sync_reset(self, env, kwargs):
        if not adapter_enabled():
            return original_sync_reset(self, env, kwargs)
        extras = {
            "ground_truth": kwargs["ground_truth"],
            "max_turns": self.max_steps,
            "data_source": kwargs.get("data_source", "unknown"),
            "initial_prompt_text": kwargs.get("initial_prompt_text", ""),
        }
        env.reset(extras)
        info = {"data_source": kwargs.get("data_source", "unknown"), "won": False}
        return kwargs["question"], info

    def _sync_step(self, env, action, do_search=True, force_terminal=False):
        if not adapter_enabled():
            return original_sync_step(self, env, action)
        out = env.step(action, do_search=do_search, force_terminal=force_terminal)
        obs_list = out["observations"]
        obs = "" if len(obs_list) == 0 else obs_list[0]["content"]
        reward = out["reward"]
        done = out["done"]
        info = dict(out.get("metadata", {}))
        info["postprocessed_action"] = out.get("postprocessed_action")
        info["won"] = bool(info.get("won", done and reward >= 1.0))
        info.setdefault("is_action_valid", True)
        info.setdefault("tool_calling", False)
        return obs, reward, done, info

    def mp_step(self, actions, do_search=True, force_terminal=False):
        if not adapter_enabled():
            return original_mp_step(self, actions)
        import asyncio
        if len(actions) > self.batch_size:
            raise ValueError(
                f"Got {len(actions)} actions, but the env was initialized with total_envs={self.batch_size}"
            )
        pad_n = self.batch_size - len(actions)
        padded_actions = list(actions) + [""] * pad_n
        valid_mask = [True] * len(actions) + [False] * pad_n
        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_step, env, act, do_search, force_terminal)
            for env, act in zip(self.envs, padded_actions)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))
        obs_list, reward_list, done_list, info_list = map(list, zip(*results))
        keep = valid_mask
        return (
            [o for o, flag in zip(obs_list, keep) if flag],
            [r for r, flag in zip(reward_list, keep) if flag],
            [d for d, flag in zip(done_list, keep) if flag],
            [i for i, flag in zip(info_list, keep) if flag],
        )

    def mp_reset(self, kwargs):
        return original_mp_reset(self, kwargs)

    step._e05_patched = True
    reset._e05_patched = True
    SearchEnv.reset = reset
    SearchEnv.step = step
    mp_mod.SearchMultiProcessEnv._sync_reset = _sync_reset
    mp_mod.SearchMultiProcessEnv._sync_step = _sync_step
    mp_mod.SearchMultiProcessEnv.step = mp_step
    mp_mod.SearchMultiProcessEnv.reset = mp_reset


def _patch_environment_manager():
    from agent_system.environments.base import to_numpy
    from agent_system.environments.env_manager import SearchEnvironmentManager

    if getattr(SearchEnvironmentManager.step, "_e05_patched", False):
        return
    original_reset = SearchEnvironmentManager.reset
    original_step = SearchEnvironmentManager.step
    original_build = SearchEnvironmentManager.build_text_obs

    def build_text_obs(self, text_obs, init=False):
        if not adapter_enabled():
            return original_build(self, text_obs, init=init)
        if init:
            return [_PLACEHOLDER] * len(text_obs)
        return list(text_obs)

    def reset(self, kwargs):
        if not adapter_enabled():
            return original_reset(self, kwargs)
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = list(obs)
        self.raw_prompts = []
        for kw in list(kwargs or []):
            self.raw_prompts.append(kw.get("raw_prompt") if isinstance(kw, dict) else None)
        self.memory.reset(batch_size=len(obs))
        observations = {
            "text": build_text_obs(self, obs, init=True),
            "image": None,
            "anchor": list(obs),
        }
        return observations, infos

    def step(self, text_actions, do_search=True, force_terminal=False):
        if not adapter_enabled():
            return original_step(self, text_actions)
        next_obs, rewards, dones, infos = self.envs.step(
            list(text_actions), do_search=do_search, force_terminal=force_terminal
        )
        for info in infos:
            info["is_action_valid"] = to_numpy(bool(info.get("is_action_valid", True)))
        observations = {
            "text": list(next_obs),
            "image": None,
            "anchor": list(next_obs),
        }
        return observations, to_numpy(rewards), to_numpy(dones), infos

    step._e05_patched = True
    SearchEnvironmentManager.build_text_obs = build_text_obs
    SearchEnvironmentManager.reset = reset
    SearchEnvironmentManager.step = step


def _patch_trajectory_collector():
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector

    if getattr(TrajectoryCollector.vanilla_multi_turn_loop, "_e05_patched", False):
        return
    original_preprocess = TrajectoryCollector.preprocess_single_sample
    original_vanilla = TrajectoryCollector.vanilla_multi_turn_loop

    def preprocess_single_sample(self, item, gen_batch, obs):
        rolling = getattr(self, "_e05_rolling", None)
        env_name = str(self.config.env.env_name).lower() if adapter_enabled() else ""
        if rolling is None or "search" not in env_name:
            return original_preprocess(self, item, gen_batch, obs)
        return _rolling_row(self, item, gen_batch, obs, rolling)

    def vanilla_multi_turn_loop(self, gen_batch, actor_rollout_wg, envs):
        env_name = str(getattr(self.config.env, "env_name", "")).lower()
        is_search = "search" in env_name or type(envs).__name__ == "SearchEnvironmentManager"
        if not (adapter_enabled() and is_search):
            return original_vanilla(self, gen_batch, actor_rollout_wg, envs)
        return _search_loop(self, gen_batch, actor_rollout_wg, envs)

    vanilla_multi_turn_loop._e05_patched = True
    TrajectoryCollector.preprocess_single_sample = preprocess_single_sample
    TrajectoryCollector.vanilla_multi_turn_loop = vanilla_multi_turn_loop


def _rolling_row(collector, item, gen_batch, obs, rolling):
    import torch
    data_source = gen_batch.non_tensor_batch["data_source"][item]
    anchor = obs.get("anchor")
    anchor_i = anchor[item] if anchor is not None else None
    input_ids = rolling["input_ids"][item]
    attention_mask = rolling["attention_mask"][item]
    position_ids = rolling["position_ids"][item]
    valid = input_ids[attention_mask.bool()]
    row = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "raw_prompt_ids": valid.tolist(),
        "anchor_obs": anchor_i,
        "index": item,
        "data_source": data_source,
    }
    if collector.config.data.get("return_raw_chat", False):
        raw = gen_batch.non_tensor_batch["raw_prompt"][item]
        row["raw_prompt"] = _as_messages(raw)
    if "multi_modal_data" in gen_batch.non_tensor_batch:
        row["multi_modal_data"] = gen_batch.non_tensor_batch["multi_modal_data"][item]
    return row


def _tokenize_list(tokenizer, texts, pad_id):
    import torch
    if not texts:
        return torch.zeros((0, 0), dtype=torch.long)
    if all(not t for t in texts):
        return torch.full((len(texts), 0), pad_id, dtype=torch.long)
    prev = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        encoded = tokenizer(list(texts), add_special_tokens=False, padding=True, return_tensors="pt")
    finally:
        tokenizer.padding_side = prev
    ids = encoded["input_ids"]
    if tokenizer.pad_token_id is not None and tokenizer.pad_token_id != pad_id:
        ids = ids.masked_fill(ids == tokenizer.pad_token_id, pad_id)
    return ids


def _pad_right(ids, length, pad_id):
    import torch
    if ids.size(1) > length:
        ids = ids[:, :length]
    if ids.size(1) < length:
        extra = torch.full((ids.size(0), length - ids.size(1)), pad_id, dtype=ids.dtype)
        ids = torch.cat([ids, extra], dim=1)
    return ids


def _left_pad_to(ids, mask, pos, length, pad_id):
    import torch
    width = ids.size(1)
    if width == length:
        return ids, mask, pos
    if width > length:
        return ids[:, -length:], mask[:, -length:], pos[:, -length:]
    pad_n = length - width
    ids = torch.nn.functional.pad(ids, (pad_n, 0), value=pad_id)
    mask = torch.nn.functional.pad(mask, (pad_n, 0), value=0)
    pos = torch.nn.functional.pad(pos, (pad_n, 0), value=0)
    return ids, mask, pos


def _build_initial_rolling(collector, gen_batch, cfg):
    import torch
    tokenizer = collector.tokenizer
    if "raw_prompt" not in gen_batch.non_tensor_batch:
        raise RuntimeError("E05 adapter requires data.return_raw_chat=True so raw_prompt is available")
    raw_prompts = gen_batch.non_tensor_batch["raw_prompt"]
    batch_size = len(raw_prompts)
    template_kwargs = collector.config.data.get("apply_chat_template_kwargs", {}) or {}
    if not isinstance(template_kwargs, dict):
        from omegaconf import OmegaConf
        template_kwargs = OmegaConf.to_container(template_kwargs, resolve=True) or {}
    messages = []
    rendered = []
    for i in range(batch_size):
        msgs = _as_messages(raw_prompts[i])
        messages.append(msgs)
        rendered.append(
            tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **template_kwargs)
        )
    max_prompt = int(cfg["max_prompt_length"])
    max_start = int(cfg["max_start_length"])
    prev_side = tokenizer.padding_side
    prev_trunc = getattr(tokenizer, "truncation_side", "right")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    try:
        encoded = tokenizer(
            rendered,
            add_special_tokens=False,
            padding="max_length",
            truncation=True,
            max_length=max_prompt,
            return_tensors="pt",
        )
    finally:
        tokenizer.padding_side = prev_side
        tokenizer.truncation_side = prev_trunc
    pad_id = _pad_id(tokenizer)
    input_ids = encoded["input_ids"]
    attention_mask = (input_ids != pad_id).to(dtype=torch.long)
    position_ids = (attention_mask.cumsum(dim=1) - 1) * attention_mask
    prompt_texts = []
    for i in range(batch_size):
        valid = input_ids[i][attention_mask[i].bool()]
        reward_ids = valid[-max_start:] if int(valid.numel()) > max_start else valid
        prompt_texts.append(tokenizer.decode(reward_ids, skip_special_tokens=False))
    input_ids, attention_mask, position_ids = _left_pad_to(
        input_ids, attention_mask, position_ids, max_prompt, pad_id
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "prompt_texts": prompt_texts,
        "messages": messages,
        "pad_id": pad_id,
    }


def _postprocess_generation(tokenizer, response_ids, pad_id, max_response):
    from e05_adapter.actions import postprocess_response_text
    texts = tokenizer.batch_decode(response_ids, skip_special_tokens=True)
    texts = [postprocess_response_text(text) for text in texts]
    retokenized = _tokenize_list(tokenizer, texts, pad_id)
    retokenized = _pad_right(retokenized, max_response, pad_id)
    # Env and reward see the retokenized action, which is the training response.
    actions = tokenizer.batch_decode(retokenized, skip_special_tokens=True)
    return retokenized, actions


def _update_rolling(rolling, response_ids, obs_ids, pad_id, max_prompt):
    from e05_adapter.tensor_helper import TensorConfig, TensorHelper
    helper = TensorHelper(
        TensorConfig(
            pad_token_id=pad_id,
            max_prompt_length=max_prompt,
            max_obs_length=max_prompt,
            max_start_length=max_prompt,
        )
    )
    pieces = [rolling["input_ids"], response_ids]
    if obs_ids is not None and obs_ids.size(1) > 0:
        pieces.append(obs_ids)
    new_ids = helper.concatenate_with_padding(pieces)
    attention = helper.create_attention_mask(new_ids)
    position = helper.create_position_ids(attention)
    width = new_ids.size(1)
    keep = min(max_prompt, width)
    new_ids = new_ids[:, -keep:]
    attention = attention[:, -keep:]
    position = position[:, -keep:]
    new_ids, attention, position = _left_pad_to(new_ids, attention, position, max_prompt, pad_id)
    rolling["input_ids"] = new_ids
    rolling["attention_mask"] = attention
    rolling["position_ids"] = position
    return rolling


def _search_loop(collector, gen_batch, actor_rollout_wg, envs):
    import numpy as np
    import torch
    import uuid
    from verl import DataProto
    from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
    from agent_system.multi_turn_rollout.utils import to_list_of_dict, torch_to_numpy
    from e05_adapter.runtime import runtime

    cfg = _cfg()
    runtime.tokenizer = collector.tokenizer
    rolling = _build_initial_rolling(collector, gen_batch, cfg)
    env_kwargs = gen_batch.non_tensor_batch.pop("env_kwargs", None)
    if env_kwargs is None:
        raise RuntimeError("E05 adapter requires env_kwargs on the batch (run prepare_e05_aligned_data.py)")
    prepared = []
    for i, kw in enumerate(list(env_kwargs)):
        copied = dict(kw)
        copied["initial_prompt_text"] = rolling["prompt_texts"][i]
        copied["raw_prompt"] = rolling["messages"][i]
        prepared.append(copied)
    obs, _infos = envs.reset(kwargs=prepared)

    batch_size = len(gen_batch.batch)
    obs_len = len(obs["text"]) if obs["text"] is not None else len(obs["image"])
    if batch_size != obs_len:
        raise AssertionError(f"gen_batch size {batch_size} does not match obs size {obs_len}")

    if collector.config.env.rollout.n > 0:
        uid_batch = []
        uid = None
        for i in range(batch_size):
            if i % collector.config.env.rollout.n == 0:
                uid = str(uuid.uuid4())
            uid_batch.append(uid)
        uid_batch = np.array(uid_batch, dtype=object)
    else:
        uid = str(uuid.uuid4())
        uid_batch = np.array([uid for _ in range(batch_size)], dtype=object)

    is_done = np.zeros(batch_size, dtype=bool)
    traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)
    total_batch_list = [[] for _ in range(batch_size)]
    total_infos = [[] for _ in range(batch_size)]
    episode_lengths = np.zeros(batch_size, dtype=np.float32)
    episode_rewards = np.zeros(batch_size, dtype=np.float32)
    tool_callings = np.zeros(batch_size, dtype=np.float32)
    pad_id = rolling["pad_id"]
    max_prompt = int(cfg["max_prompt_length"])
    max_response = int(cfg["max_response_length"])
    max_obs = int(cfg["max_obs_length"])
    max_turns = int(cfg["max_turns"])
    final_rollout = bool(cfg.get("final_rollout", True))
    collector._e05_rolling = rolling
    try:
        for step_idx in range(int(collector.config.env.max_steps)):
            active_masks = np.logical_not(is_done)
            if not active_masks.any():
                break
            is_final = final_rollout and step_idx >= max_turns
            batch = collector.preprocess_batch(gen_batch=gen_batch, obs=obs)
            prompt_ids = batch.batch["input_ids"]
            prompt_mask = batch.batch["attention_mask"]
            prompt_pos = batch.batch["position_ids"]
            active_idx = np.flatnonzero(active_masks)
            active_tensor = torch.as_tensor(active_idx, dtype=torch.long)
            raw_all = batch.non_tensor_batch["raw_prompt_ids"]
            active_proto = DataProto.from_dict(
                tensors={
                    "input_ids": prompt_ids.index_select(0, active_tensor),
                    "attention_mask": prompt_mask.index_select(0, active_tensor),
                    "position_ids": prompt_pos.index_select(0, active_tensor),
                },
                non_tensors={
                    "raw_prompt_ids": np.array([raw_all[i] for i in active_idx], dtype=object),
                },
                meta_info=dict(gen_batch.meta_info or {}),
            )
            padded, pad_size = pad_dataproto_to_divisor(active_proto, actor_rollout_wg.world_size)
            generated = unpad_dataproto(actor_rollout_wg.generate_sequences(padded), pad_size=pad_size)
            resp_active, text_active = _postprocess_generation(
                collector.tokenizer, generated.batch["responses"].detach().cpu(), pad_id, max_response
            )
            responses = torch.full((batch_size, max_response), pad_id, dtype=torch.long)
            responses.index_copy_(0, active_tensor, resp_active)
            text_actions = [""] * batch_size
            for slot, text in zip(active_idx.tolist(), text_active):
                text_actions[slot] = text

            next_obs, rewards, dones, infos = envs.step(
                text_actions, do_search=not is_final, force_terminal=is_final
            )
            if len(getattr(rewards, "shape", ())) == 2:
                rewards = rewards.squeeze(1)
            if len(getattr(dones, "shape", ())) == 2:
                dones = dones.squeeze(1)
            rewards = np.asarray(rewards, dtype=np.float32)
            dones = np.asarray(dones, dtype=bool)

            resp_mask = (responses != pad_id).to(dtype=prompt_mask.dtype)
            # Continue positions through the response span, including right padding.
            last_pos = prompt_pos[:, -1:]
            delta = torch.arange(1, max_response + 1, dtype=prompt_pos.dtype).unsqueeze(0)
            resp_pos = last_pos + delta
            full_ids = torch.cat([prompt_ids, responses], dim=-1)
            full_mask = torch.cat([prompt_mask, resp_mask], dim=-1)
            full_pos = torch.cat([prompt_pos, resp_pos], dim=-1)
            from tensordict import TensorDict
            batch.batch = TensorDict(
                {
                    "prompts": prompt_ids,
                    "responses": responses,
                    "input_ids": full_ids,
                    "attention_mask": full_mask,
                    "position_ids": full_pos,
                },
                batch_size=[batch_size],
            )
            batch.non_tensor_batch["uid"] = uid_batch
            batch.non_tensor_batch["traj_uid"] = traj_uid
            batch.non_tensor_batch["is_action_valid"] = np.array(
                [bool(info.get("is_action_valid", True)) for info in infos], dtype=bool
            )
            if infos and "tool_calling" in infos[0]:
                tool_callings[active_masks] += np.array(
                    [float(bool(info.get("tool_calling", False))) for info in infos], dtype=np.float32
                )[active_masks]
            episode_rewards[active_masks] += rewards[active_masks]
            episode_lengths[active_masks] += 1
            batch.non_tensor_batch["rewards"] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch["active_masks"] = torch_to_numpy(active_masks, is_object=True)
            batch_list = to_list_of_dict(batch)
            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])
            is_done = np.logical_or(is_done, dones)

            obs_texts = list(next_obs["text"])
            for i in range(batch_size):
                if (not active_masks[i]) or dones[i]:
                    obs_texts[i] = ""
            obs_ids = _tokenize_list(collector.tokenizer, obs_texts, pad_id)
            if obs_ids.size(1) > max_obs:
                obs_ids = obs_ids[:, :max_obs]
            _update_rolling(rolling, responses, obs_ids, pad_id, max_prompt)
            collector._e05_rolling = rolling
            obs = next_obs
            if is_done.all():
                break
    finally:
        collector._e05_rolling = None
        runtime.tokenizer = None

    success = envs.success_evaluator(
        total_infos=total_infos,
        total_batch_list=total_batch_list,
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
    )
    return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings


apply()
