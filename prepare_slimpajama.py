"""Stream SlimPajama-627B, tokenize + pack into ctx=seq_len blocks, cap at
data.target_tokens, and save_to_disk at data.cache_path.

Unlike prepare.py (which materializes a small named subset), SlimPajama-627B
is far too large to load non-streaming, so we stream the train split, pack a
rolling token buffer into fixed seq_len blocks, and stop once we have enough.

The HF *fast* tokenizer multithreads across a batched call (Rust/rayon), so a
single Python process already saturates cores -- no num_proc needed.

Usage:
    python prepare_slimpajama.py data=slimpajama_15bt
    python prepare_slimpajama.py data=slimpajama_15bt data.target_tokens=5_000_000_000
"""

import math
import os

import hydra
from datasets import Dataset, load_dataset
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer
from transformers.utils import logging

logger = logging.get_logger(__name__)


def block_stream(stream, tok, seq_len, target_blocks, log_every, batch_docs=1000):
    """Yield {'input_ids': [seq_len ints]} packed blocks until target_blocks."""
    buf: list[int] = []
    texts: list[str] = []
    produced = 0

    def flush_texts():
        nonlocal produced
        # one batched (multithreaded) tokenizer call, no special tokens beyond
        # the tokenizer's own add_bos (Llama default) -> doc boundary = next BOS
        for ids in tok(texts)["input_ids"]:
            buf.extend(ids)
        texts.clear()
        n_full = len(buf) // seq_len
        for i in range(n_full):
            yield {"input_ids": buf[i * seq_len : (i + 1) * seq_len]}
            produced += 1
            if produced % log_every == 0:
                logger.info(
                    f"  packed {produced:,}/{target_blocks:,} blocks "
                    f"({produced * seq_len / 1e9:.2f}B tokens)"
                )
            if produced >= target_blocks:
                return
        del buf[: n_full * seq_len]

    for ex in stream:
        t = ex.get("text")
        if not t:
            continue
        texts.append(t)
        if len(texts) >= batch_docs:
            yield from flush_texts()
            if produced >= target_blocks:
                return
    # tail
    if texts:
        yield from flush_texts()


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    logging.set_verbosity_info()
    d = cfg.data
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    if os.path.exists(d.cache_path):
        logger.info(f"Cache already exists at {d.save_dir} -- nothing to do.")
        return

    tok = AutoTokenizer.from_pretrained(
        d.tokenizer,
        trust_remote_code=True,
        add_bos_token=True,
        add_eos_token=False,
    )

    target_blocks = math.ceil(int(d.target_tokens) / d.seq_len)
    logger.info(
        f"Streaming {d.dataset} [{d.split}] -> {target_blocks:,} blocks "
        f"of {d.seq_len} = {target_blocks * d.seq_len / 1e9:.2f}B tokens"
    )

    stream = load_dataset(d.dataset, split=d.split, streaming=True)
    # Reservoir-shuffle the doc stream so packed blocks mix SlimPajama domains
    # rather than following on-disk shard order.
    stream = stream.shuffle(seed=d.seed, buffer_size=int(d.shuffle_buffer))

    def gen():
        yield from block_stream(
            stream, tok, d.seq_len, target_blocks, int(d.log_every_blocks)
        )

    ds = Dataset.from_generator(gen)  # writes Arrow to disk incrementally
    logger.info(f"Saving {len(ds):,} blocks to {d.cache_path}")
    ds.save_to_disk(d.cache_path)
    logger.info(
        f"Done. {len(ds):,} x {d.seq_len} = {len(ds) * d.seq_len / 1e9:.2f}B tokens."
    )


if __name__ == "__main__":
    main()
