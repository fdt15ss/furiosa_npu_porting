import sys
from huggingface_hub import snapshot_download
print(snapshot_download('Qwen/Qwen3.5-9B',revision=sys.argv[1],local_dir=sys.argv[2],max_workers=8,
  allow_patterns=['*.safetensors','model.safetensors.index.json','config.json','generation_config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja','preprocessor_config.json','video_preprocessor_config.json','vocab.json','merges.txt']))
