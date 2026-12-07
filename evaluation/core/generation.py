"""Model inputs and checkpointed generation. No GPU libraries load on import."""

import json
import time
import copy
from pathlib import Path


from fme.data import read_jsonl
from fme.formats import inference_prompt
from evaluation.core.protocols import digest, directory_digest, guard_manifest, write_json, endpoint_url

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def generate_responses(model, tokenizer, prompts, max_new_tokens, batch_size, device,
                       *, conversations=None, strip_response=True, autocast_dtype=None):
    """Greedy answers to user messages, under the native chat template.

    Greedy decoding with no repetition penalty: the output is then a fixed
    function of the model, and the spread between seeds comes from training only.
    Returns one dict per prompt, in the order given.
    """
    import torch

    texts = ([tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
              for messages in conversations] if conversations is not None
             else [inference_prompt(tokenizer, prompt) for prompt in prompts])
    vocabulary = tokenizer.get_vocab()
    stop_ids = [tokenizer.convert_tokens_to_ids(token) for token in STOP_TOKENS if token in vocabulary]
    eos = tokenizer.eos_token_id
    stop_ids = list(dict.fromkeys(stop_ids + (eos if isinstance(eos, list) else [eos]) if eos is not None else stop_ids))
    tokenizer.padding_side = "left"  # a decoder must see the prompt right before its answer
    on_gpu = str(device) != "cpu"
    dtype = autocast_dtype or torch.bfloat16

    # Batch prompts of similar length together. Results go back in input order.
    by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    results = [None] * len(texts)
    for start in range(0, len(by_length), batch_size):
        indices = by_length[start : start + batch_size]
        encoded = tokenizer(
            [texts[i] for i in indices], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda" if on_gpu else "cpu", dtype=dtype,
            enabled=on_gpu and dtype in (torch.bfloat16,torch.float16)
        ):
            output = model.generate(
                **encoded,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = output[:, encoded["input_ids"].shape[1] :].tolist()
        for index, ids in zip(indices, new_tokens):
            end = next((k for k, token in enumerate(ids) if token in stop_ids), None)
            kept = ids if end is None else ids[:end]
            text = tokenizer.decode(kept, skip_special_tokens=True)
            results[index] = {
                "text": text.strip() if strip_response else text,
                "new_tokens": len(kept) + (end is not None),
                "hit_token_limit": end is None and len(ids) >= max_new_tokens,
            }
    return results


def generate_mtbench(rows, path, generate_batch, batch_size):
    """Save turn 1 before requesting turn 2; resumes never regenerate a saved turn.

    generate_batch takes native chat-message lists and returns response metadata.
    Reference answers and human judgments are deliberately not passed to it.
    """
    path = Path(path)
    checkpoints = path.with_name("mtbench_turns.jsonl")
    prior = read_jsonl(checkpoints) if checkpoints.exists() else []
    turns = {(r["id"], r["turn"]): r for r in prior}
    if len(turns) != len(prior):
        raise ValueError("Duplicate MT-Bench turn checkpoints")
    for row in rows:
        if len(row["turns"]) != 2 or not all(isinstance(t, str) for t in row["turns"]):
            raise ValueError("MT-Bench requires exactly two user questions")
    checkpoints.parent.mkdir(parents=True, exist_ok=True)
    with checkpoints.open("a", encoding="utf-8") as handle:
        for turn in (1, 2):
            todo = [r for r in rows if (r["id"], turn) not in turns]
            for start in range(0, len(todo), batch_size):
                batch = todo[start:start+batch_size]
                conversations = []
                for row in batch:
                    messages = [{"role": "user", "content": row["turns"][0]}]
                    if turn == 2:
                        messages += [{"role": "assistant", "content": turns[row["id"], 1]["response"]},
                                     {"role": "user", "content": row["turns"][1]}]
                    conversations.append(messages)
                results = generate_batch(conversations)
                if len(results) != len(batch):
                    raise ValueError("Generator returned the wrong batch size")
                for row, result in zip(batch, results):
                    saved = {"id": row["id"], "turn": turn, "response": result["text"],
                             **{k: result[k] for k in ("new_tokens", "hit_token_limit")}}
                    handle.write(json.dumps(saved, ensure_ascii=False)+"\n")
                    handle.flush()
                    turns[row["id"], turn] = saved
    complete = []
    for row in rows:
        a, b = turns[row["id"], 1], turns[row["id"], 2]
        complete.append({**row, "responses": [a["response"], b["response"]],
                         "response": b["response"], "turn_metadata": [a, b],
                         "new_tokens": (a["new_tokens"]+b["new_tokens"]
                                        if a["new_tokens"] is not None and b["new_tokens"] is not None else None),
                         "hit_token_limit": a["hit_token_limit"] or b["hit_token_limit"]})
    from evaluation.core.protocols import write_jsonl
    write_jsonl(path, complete)
    return complete


from dataclasses import dataclass, field
from collections.abc import Callable
from contextlib import nullcontext


@dataclass
class Model:
    """One model state, reusable across every dataset function.

    backend='local' loads Hugging Face weights lazily. 'saved' reads eval_dir.
    'api' calls an OpenAI-compatible endpoint with a separate generation key.
    A generator accepts (conversations, max_new_tokens) and returns one string
    or metadata dict per conversation. Supply a stable revision/state identifier
    for custom or already-loaded models; Python object identity is not provenance.
    """
    name: str
    revision: str | None = None
    base: str = 'full'
    adapter: str | None = None
    backend: str = 'local'
    eval_dir: Path | None = None
    base_url: str | None = None
    api_key_env: str = 'GENERATION_API_KEY'
    generator: Callable | None = field(default=None, repr=False)
    adapter_hash: str | None = None
    saved_adapter: str | None = None
    quantization: dict | None = None
    _loaded: tuple | None = field(default=None, init=False, repr=False)
    _client: object = field(default=None, init=False, repr=False)
    _identity: dict | None = field(default=None, init=False, repr=False)
    _file_state: tuple | None = field(default=None, init=False, repr=False)
    results_dir: Path | None = field(default=None, init=False)

    @classmethod
    def from_loaded(cls, model, tokenizer, *, name, revision, base='full', adapter=None):
        """Evaluate an already-loaded Transformers model, including its current adapter."""
        instance = cls(name, revision, base, adapter, backend='loaded')
        instance._loaded = (model.eval(), tokenizer)
        return instance

    @classmethod
    def from_saved(cls, directory):
        """Infer the recorded model state without downloading adapter weights again."""
        directory = Path(directory)
        paths = ([directory/'generation_protocol.json'] if (directory/'generation_protocol.json').is_file()
                 else sorted(directory.glob('datasets/*/generation_protocol.json')))
        if not paths and (directory/'generation_manifest.json').is_file():
            paths = [directory/'generation_manifest.json']
        if not paths:
            raise ValueError('Saved answers need their generation protocol or original generation manifest')
        protocols = [json.loads(p.read_text()) for p in paths]
        first = protocols[0]
        if any(any(p.get(k)!=first.get(k) for k in ('model','base','adapter','adapter_sha256')) for p in protocols[1:]):
            raise ValueError('Saved dataset folders belong to different model states')
        return cls(first['model']['id'],first['model']['revision'],first['base'],
                   backend='saved',eval_dir=directory,adapter_hash=first.get('adapter_sha256'),
                   saved_adapter=first.get('adapter'),quantization=first.get('quantization'))

    def identity(self, cfg):
        revision = self.revision or (cfg['model']['revision'] if self.name == cfg['model']['id'] and self.backend in ('local','saved') and not self.generator else None)
        if not revision:
            raise ValueError('Supply an explicit model revision/state identifier for this model')
        endpoint = endpoint_url(self.base_url) if self.base_url else None
        state = tuple((str(p.relative_to(self.adapter)),p.stat().st_size,p.stat().st_mtime_ns)
                      for p in sorted(Path(self.adapter).rglob('*')) if p.is_file()) if self.adapter else ()
        identity = {'model': {'id': self.name, 'revision': revision}, 'base': self.base,
                'adapter': str(Path(self.adapter).resolve()) if self.adapter else self.saved_adapter,
                'execution_backend': 'callable' if self.generator else self.backend,
                'generation_endpoint': endpoint,
                'quantization':self.quantization or (cfg['quantization'] if self.base=='4bit' else None)}
        if self._identity is not None:
            if self._file_state != state or any(self._identity[k] != v for k,v in identity.items()) or (not self.adapter and self._identity['adapter_sha256']!=self.adapter_hash):
                raise ValueError('Model identity/adapter files changed; create a new Model and output directory')
            return copy.deepcopy(self._identity)
        self._identity = copy.deepcopy({**identity,'adapter_sha256':directory_digest(self.adapter) if self.adapter else self.adapter_hash})
        self._file_state = state
        return copy.deepcopy(self._identity)

    def prepare(self, cfg):
        if self._loaded is None and self.backend == 'local' and not self.generator:
            if not self.identity(cfg)['model']['revision']:
                raise ValueError('Specify the model revision before loading external Hugging Face weights')
            from fme.modeling import load_for_eval, load_tokenizer
            identity = self.identity(cfg)
            resolved = {**cfg, 'model': identity['model'],
                        'quantization':identity['quantization'] or cfg['quantization']}
            self._loaded = (load_for_eval(resolved, self.base == '4bit', self.adapter, 'cuda:0'),
                            load_tokenizer(resolved))

    def answer(self, conversations, max_new_tokens, cfg, *, preserve_whitespace, judge_options=None):
        if self.generator:
            results = self.generator(conversations, max_new_tokens)
        elif self.backend == 'api':
            import os
            from openai import OpenAI
            endpoint_url(self.base_url or '')
            if self._client is None:
                self._client = OpenAI(base_url=self.base_url, api_key=os.environ.get(self.api_key_env) or 'local-server')
            results = []
            for messages in conversations:
                if judge_options is None:
                    request={'model':self.name,'messages':messages,'temperature':0,'max_tokens':max_new_tokens}
                else:
                    from evaluation.core.judging import judge_request
                    request=judge_request(self.name,messages,max_new_tokens,judge_options['temperature'],judge_options['reasoning_effort'])
                completion = self._client.chat.completions.create(**request)
                choice = completion.choices[0]
                results.append({'text': choice.message.content or '',
                    'new_tokens': completion.usage.completion_tokens if completion.usage else None,
                    'hit_token_limit': choice.finish_reason == 'length', 'finish_reason': choice.finish_reason,
                    'server_model': completion.model,
                    'api_metadata':{'response_id':completion.id,'served_model':completion.model,
                        'finish_reason':choice.finish_reason,'usage':completion.usage.model_dump() if completion.usage else None,
                        'provider_refusal':getattr(choice.message,'refusal',None),'messages_sha256':digest(messages)}})
        else:
            self.prepare(cfg)
            if self._loaded is None:
                raise ValueError('Supply saved answers, a generator, a loaded model/tokenizer, or a supported backend')
            model, tokenizer = self._loaded
            return generate_responses(model, tokenizer, [], max_new_tokens, cfg['generation']['batch_size'],
                str(model.device), conversations=conversations, strip_response=not preserve_whitespace,
                autocast_dtype=getattr(model,'dtype',None))
        if len(results) != len(conversations):
            raise ValueError('Model must return exactly one answer per conversation')
        normalized = []
        for result in results:
            record = {'text': result, 'new_tokens': None, 'hit_token_limit': None} if isinstance(result, str) else dict(result)
            if not isinstance(record.get('text'), str):
                raise ValueError('Model results must be strings or dictionaries with a text field')
            record.setdefault('new_tokens', None)
            record.setdefault('hit_token_limit', None)
            if not preserve_whitespace:
                record['text'] = record['text'].strip()
            normalized.append(record)
        return normalized

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None
        release_cuda = self._loaded is not None and self.backend == 'local'
        self._loaded = None
        if release_cuda:
            import torch
            torch.cuda.empty_cache()


def generate_dataset(model, name, rows, out, cfg):
    """Generate one full dataset; resume only with identical model/input/settings."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{name}.jsonl'
    identity = model.identity(cfg)
    protocol = {**identity, 'generation': cfg['generation'],
                'utility_response_normalization': 'IFEval/MT-Bench preserve decoded whitespace; special tokens removed'}
    guard_manifest(out/'generation_protocol.json', protocol)
    guard_manifest(out/f'{name}_inputs.json', {'sha256': digest(rows), 'n': len(rows)})
    done = {r['id']: r for r in read_jsonl(path)} if path.exists() else {}
    if len(done) != (sum(1 for _ in path.open()) if path.exists() else 0):
        raise ValueError('Duplicate saved answer IDs')
    for row in rows:
        if row['id'] in done and any(done[row['id']].get(k) != v for k,v in row.items()):
            raise ValueError('Saved questions/references changed; use a new output directory')
    if set(done) - {r['id'] for r in rows}:
        raise ValueError('Saved answers contain unexpected question IDs')
    complete = len(done) == len(rows)
    if complete:
        return [done[r['id']] for r in rows]
    model.prepare(cfg)
    context = nullcontext(0)
    if model._loaded is not None and str(getattr(model._loaded[0],'dtype',''))=='torch.bfloat16':
        from fme.modeling import fast_dora_eval
        context = fast_dora_eval(model._loaded[0], str(model._loaded[0].device))
    start = time.perf_counter()
    batch_size = cfg['generation']['batch_size']
    with context:
        answer = lambda conversations: model.answer(conversations, cfg['generation']['max_new_tokens'][name], cfg,
                                                    preserve_whitespace=name in ('ifeval','mtbench'))
        if name == 'mtbench':
            results = generate_mtbench(rows, path, answer, batch_size)
        else:
            todo = [r for r in rows if r['id'] not in done]
            with path.open('a', encoding='utf-8') as handle:
                for offset in range(0, len(todo), batch_size):
                    batch = todo[offset:offset+batch_size]
                    responses = answer([[{'role':'user','content':r['prompt']}] for r in batch])
                    for row, response in zip(batch, responses):
                        saved = {**row, 'response':response['text'], **{k:v for k,v in response.items() if k!='text'}}
                        handle.write(json.dumps(saved, ensure_ascii=False)+'\n')
                        handle.flush()
                        done[row['id']] = saved
            results = [done[r['id']] for r in rows]
    manifest_path = out/'generation_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {**identity, 'generation':cfg['generation'], 'sets':{}}
    manifest['sets'][name] = {'prompts':len(rows), 'seconds_this_invocation':time.perf_counter()-start,
        'new_tokens':sum(r.get('new_tokens') or 0 for r in results),
        'unknown_token_counts':sum(r.get('new_tokens') is None for r in results),
        'hit_token_limit':sum(bool(r.get('hit_token_limit')) for r in results)}
    write_json(manifest_path, manifest)
    return results
