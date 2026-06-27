import os
import torch
from PIL import Image

AVAILABLE_MODELS = [
    {
        'id': 'google/siglip-base-patch16-224',
        'name': 'SigLIP Base',
        'type': 'siglip',
        'dim': 768,
        'description': 'Lightweight · CLIP-style image-text alignment',
    },
    {
        'id': 'google/siglip-so400m-patch14-384',
        'name': 'SigLIP SO400M',
        'type': 'siglip',
        'dim': 1152,
        'description': 'Large · high-quality image-text alignment',
    },
    {
        'id': 'google/siglip2-base-patch16-224',
        'name': 'SigLIP2 Base',
        'type': 'siglip',
        'dim': 768,
        'description': 'Improved SigLIP · native image-text alignment',
    },
    {
        'id': 'google/siglip2-so400m-patch16-384',
        'name': 'SigLIP2 SO400M',
        'type': 'siglip',
        'dim': 1152,
        'description': 'Large improved SigLIP · best quality',
    },
    {
        'id': 'Qwen/Qwen2.5-VL-3B-Instruct',
        'name': 'Qwen2.5-VL 3B',
        'type': 'qwen',
        'dim': 1280,
        'description': 'Vision-language model · vision encoder embeddings',
    },
]

_model_cache = {}


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


class SigLIPModel:
    def __init__(self, model_id):
        from transformers import AutoProcessor, AutoModel

        self.model_id = model_id
        self.device = get_device()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    def encode_image(self, image_path):
        image = Image.open(image_path).convert('RGB')
        inputs = self.processor(images=image, return_tensors='pt').to(self.device)
        with torch.no_grad():
            features = self.model.get_image_features(pixel_values=inputs['pixel_values'])
        return features.squeeze().cpu().float().numpy().tolist()

    def encode_text(self, text):
        inputs = self.processor(
            text=text,
            return_tensors='pt',
            padding='max_length',
            max_length=64,
            truncation=True,
        ).to(self.device)
        with torch.no_grad():
            features = self.model.get_text_features(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
            )
        return features.squeeze().cpu().float().numpy().tolist()

    @property
    def dim(self):
        info = next((m for m in AVAILABLE_MODELS if m['id'] == self.model_id), None)
        return info['dim'] if info else 768


class QwenVLModel:
    def __init__(self, model_id='Qwen/Qwen2.5-VL-3B-Instruct'):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        self.model_id = model_id
        self.device = get_device()
        dtype = torch.float16 if self.device in ('cuda', 'mps') else torch.float32

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map='auto' if self.device == 'cuda' else None,
        )
        if self.device != 'cuda':
            self.model = self.model.to(self.device)
        self.model.eval()
        self._dim = None

    def encode_image(self, image_path):
        from qwen_vl_utils import process_vision_info

        messages = [{
            'role': 'user',
            'content': [
                {'type': 'image', 'image': f'file://{os.path.abspath(image_path)}'},
                {'type': 'text', 'text': ''},
            ],
        }]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, padding=True, return_tensors='pt'
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            # transformers 5.x: visual lives on model.model, not model
            vision_out = self.model.model.visual(
                inputs['pixel_values'], grid_thw=inputs['image_grid_thw']
            )
            # capture_outputs decorator may return a tuple or a dataclass
            if isinstance(vision_out, torch.Tensor):
                hidden = vision_out
            elif hasattr(vision_out, 'last_hidden_state'):
                hidden = vision_out.last_hidden_state
            else:
                hidden = vision_out[0]
            embedding = hidden.mean(dim=0).cpu().float().numpy()

        import numpy as np
        embedding = np.nan_to_num(embedding, nan=0.0, posinf=1.0, neginf=-1.0)

        if self._dim is None:
            self._dim = len(embedding)

        return embedding.tolist()

    def encode_text(self, text):
        import numpy as np

        inputs = self.processor.tokenizer(
            text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=256,
        )
        input_ids = inputs['input_ids'].to(self.model.device)
        attention_mask = inputs.get('attention_mask', torch.ones_like(input_ids)).to(self.model.device)

        with torch.no_grad():
            # transformers 5.x: language_model is the correct sub-module name
            outputs = self.model.model.language_model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            text_emb = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
            text_emb = text_emb.squeeze().cpu().float().numpy()

        text_emb = np.nan_to_num(text_emb, nan=0.0, posinf=1.0, neginf=-1.0)

        target_dim = self._dim or 1280
        if len(text_emb) > target_dim:
            text_emb = text_emb[:target_dim]
        elif len(text_emb) < target_dim:
            text_emb = np.pad(text_emb, (0, target_dim - len(text_emb)))

        return text_emb.tolist()

    @property
    def dim(self):
        return self._dim or 1280


def get_model(model_id):
    if model_id not in _model_cache:
        info = next((m for m in AVAILABLE_MODELS if m['id'] == model_id), None)
        if info is None:
            raise ValueError(f'Unknown model: {model_id}')
        if info['type'] == 'siglip':
            _model_cache[model_id] = SigLIPModel(model_id)
        elif info['type'] == 'qwen':
            _model_cache[model_id] = QwenVLModel(model_id)
        else:
            raise ValueError(f'Unknown model type: {info["type"]}')
    return _model_cache[model_id]
