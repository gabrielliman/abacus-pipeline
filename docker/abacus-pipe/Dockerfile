# Image for the pipelined-MAB (Abacus) experiments on Polyaxon: vLLM 0.29 (from the multimodelsched base)
# plus palimpzest's runtime dependencies. The palimpzest source itself is uploaded with each job and installed
# with `pip install -e . --no-deps` at job start (see polyaxon/run_job.sh), so code changes never need a rebuild.
#
# Build (context = this directory, with palimpzest's pyproject.toml copied in by build.sh):
#   docker/abacus-pipe/build.sh <tag>
FROM gabrielliman/multimodelsched:vllm0.29-cu129

# Freeze what vLLM needs so palimpzest's deps cannot move it.
RUN pip freeze | grep -iE '^(vllm|torch|torchvision|torchaudio|transformers|tokenizers|numpy|xformers|flashinfer[a-z_-]*|triton|openai|pydantic|pydantic-core|fastapi)==' > /opt/constraints.txt \
 && cat /opt/constraints.txt

COPY pyproject.toml /opt/pz-build/pyproject.toml
# Install palimpzest's dependencies except the ones pinned to versions that conflict with vLLM's stack.
# `openai` is constrained to vLLM's version (palimpzest only needs >=1.0).
RUN cd /opt/pz-build \
 && python -c "import tomllib,re; deps=tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']; print('\n'.join(d for d in deps if re.split(r'[<>=~\[ ]', d)[0] not in {'numpy','psutil','tqdm','sentence-transformers','openai','fastapi','gradio'}))" > requirements.txt \
 && cat requirements.txt \
 && pip install --no-cache-dir -c /opt/constraints.txt -r requirements.txt psutil tqdm sentence-transformers

RUN python - <<'PY'
import chromadb, datasets, litellm, openai, sentence_transformers, torch, transformers, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| transformers", transformers.__version__, "| chromadb", chromadb.__version__,
      "| datasets", datasets.__version__, "| openai", openai.__version__, "| litellm ok")
assert vllm.__version__.startswith("0.29."), vllm.__version__
PY

ENV HF_HOME=/scratch/hpc4ai/hf_cache \
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /workspace
CMD ["bash"]
