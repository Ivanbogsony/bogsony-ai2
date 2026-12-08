"""Локальное обучение и поиск похожих изображений bogsony ai."""

import hashlib
import json
import os
import pickle
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from config import PATHS, AppPaths, file_lock
from security import ADMIN_SESSION


_GRID = 8
_PATCH = 8
_SIDE = _GRID * _PATCH
_BINS = 8
_FEATURES = 9 + _BINS
_EMBEDDING = 64
_VERSION = 1
_PPM_SPACE = rb"(?:[ \t\r\n\v\f]|#[^\r\n]*[\r\n])+"
_PPM_HEADER = re.compile(_PPM_SPACE.join((rb"P6", rb"(\d+)", rb"(\d+)", rb"255")) + rb"\s")


def _read_image(path: Path) -> tuple[Tensor, tuple[int, int]]:
    with path.open("rb") as source:
        magic = source.read(3)
        if len(magic) == 3 and magic[:2] == b"P6" and magic[2] in b" \t\r\n\v\f":
            source.seek(0)
            header = _PPM_HEADER.match(source.read(65536))
        else:
            header = None
        if header is not None:
            width, height = map(int, header.groups())
            size = width * height * 3
            source.seek(header.end())
            available = os.fstat(source.fileno()).st_size - source.tell()
            if width < 1 or height < 1 or size > available:
                raise ValueError(f"{path}: неверные размеры или неполные данные PPM.")
            if header.group().endswith(b"\r") and available == size + 1 and source.read(1) != b"\n":
                source.seek(header.end())
            raw = bytearray(source.read(size))
            if len(raw) != size:
                raise ValueError(f"{path}: неполные данные PPM.")
            pixels = torch.frombuffer(raw, dtype=torch.uint8).reshape(height, width, 3)
            pixels = pixels.permute(2, 0, 1).unsqueeze(0).float().div_(255)
            resized = F.interpolate(pixels, (_SIDE, _SIDE), mode="bilinear",
                                    align_corners=False, antialias=True)
            return resized[0].permute(1, 2, 0), (width, height)

        try:
            from PIL import Image, ImageOps
        except ImportError as error:
            raise RuntimeError(
                f"{path}: установите Pillow (python -m pip install Pillow) "
                "или используйте бинарный PPM P6 с максимумом 255."
            ) from error

        with Image.open(source) as image:
            oriented = ImageOps.exif_transpose(image)
            size = oriented.size
            thumbnail = oriented.convert("RGBA").resize((_SIDE, _SIDE), Image.Resampling.BILINEAR)
            rgb = Image.new("RGB", thumbnail.size, "white")
            rgb.paste(thumbnail, mask=thumbnail.getchannel("A"))
            pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
            return pixels.reshape(_SIDE, _SIDE, 3).float().div_(255), size


def _patch_features(pixels: Tensor) -> tuple[Tensor, Tensor]:
    patches = pixels.unfold(0, _PATCH, _PATCH).unfold(1, _PATCH, _PATCH)
    patches = patches.permute(0, 1, 3, 4, 2).reshape(-1, _PATCH, _PATCH, 3)
    luma = (patches * pixels.new_tensor((0.2126, 0.7152, 0.0722))).sum(dim=-1)
    brightness = luma.mean(dim=(1, 2))
    contrast = luma.std(dim=(1, 2), unbiased=False)
    gradient_x = luma.diff(dim=2).abs().mean(dim=(1, 2))
    gradient_y = luma.diff(dim=1).abs().mean(dim=(1, 2))
    bins = (luma * _BINS).long().clamp(0, _BINS - 1)
    histogram = F.one_hot(bins, _BINS).float().mean(dim=(1, 2))
    axis = (torch.arange(_GRID, dtype=pixels.dtype, device=pixels.device) + 0.5) / _GRID
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    coordinates = torch.stack((x.flatten(), y.flatten()), dim=1)
    tones = torch.stack((brightness, contrast, gradient_x, gradient_y), dim=1)
    features = torch.cat((patches.mean(dim=(1, 2)), tones, histogram, coordinates), dim=1)
    return features, luma


class BogsonyVisionEncoder(nn.Module):
    """Преобразует батч [B, 64, 17] в нормированные векторы [B, 64]."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_encoder = nn.Sequential(nn.Linear(_FEATURES, 16), nn.GELU())
        self.projection = nn.Linear(_GRID * _GRID * 16, _EMBEDDING)

    def forward(self, patches: Tensor) -> Tensor:
        if patches.ndim != 3 or patches.shape[1:] != (_GRID * _GRID, _FEATURES):
            raise ValueError(f"Ожидался тензор [batch, {_GRID * _GRID}, {_FEATURES}].")
        encoded = self.patch_encoder(patches).flatten(start_dim=1)
        return F.normalize(self.projection(encoded), dim=1)


def _annotation(row: dict, directory: Path) -> dict:
    image = row.get("image_path", row.get("image", row.get("path")))
    text = row.get("text", row.get("caption", ""))
    labels = row.get("labels", [])
    if isinstance(labels, str):
        labels = [labels]
    if not isinstance(image, str) or not image.strip():
        raise ValueError("Требуется непустой путь image_path.")
    if not isinstance(text, str) or not isinstance(labels, list) or not all(
        isinstance(label, str) for label in labels
    ):
        raise ValueError("text должен быть строкой, labels — строкой или списком строк.")
    text = text.strip()
    labels = list(dict.fromkeys(label.strip() for label in labels if label.strip()))
    if not text and not labels:
        raise ValueError("Требуется непустой text или хотя бы одна метка в labels.")
    path = (directory / Path(image).expanduser()).resolve()
    return {"image_path": str(path), "text": text, "labels": labels}


def _text_target(record: dict) -> Tensor:
    text = record["text"].casefold()
    words = re.findall(r"\w+", text) or ([text] if text else [])
    terms = {f"text:{word}" for word in words}
    terms.update(f"label:{label.casefold()}" for label in record["labels"])
    # Общие слова и метки добавляют в целевой вектор одинаковые компоненты.
    digests = [hashlib.blake2b(term.encode("utf-8"), digest_size=_EMBEDDING).digest()
               for term in sorted(terms)]
    values = torch.tensor([list(digest) for digest in digests], dtype=torch.float32)
    return F.normalize(values.mean(dim=0).sub_(127.5), dim=0)


class LocalVisionEngine:
    """Извлекает признаки и ищет подписи в локальной базе примеров."""

    def __init__(self, *, paths: AppPaths = PATHS, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.checkpoint_path = paths.root / "vision" / "encoder.pt"
        self._lock = self.checkpoint_path.with_suffix(".lock")
        self._state: tuple[BogsonyVisionEncoder, list[dict], Tensor] | None = None
        if self.checkpoint_path.exists():
            with file_lock(self._lock):
                self._state = self._load()

    def _load(self) -> tuple[BogsonyVisionEncoder, list[dict], Tensor]:
        path = self.checkpoint_path
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(payload, dict) or payload.get("version") != _VERSION:
                raise ValueError("Неподдерживаемая версия весов.")
            records, embeddings = payload["records"], payload["embeddings"]
            if (
                not isinstance(records, list) or not records
                or not all(isinstance(record, dict)
                           and isinstance(record.get("image_path"), str)
                           and isinstance(record.get("text"), str)
                           and isinstance(record.get("labels"), list)
                           and all(isinstance(label, str) for label in record["labels"])
                           for record in records)
                or not isinstance(embeddings, Tensor)
                or embeddings.shape != (len(records), _EMBEDDING)
                or embeddings.dtype != torch.float32 or not torch.isfinite(embeddings).all()
            ):
                raise ValueError("Некорректная база изображений.")
            model = BogsonyVisionEncoder()
            model.load_state_dict(payload["state_dict"], strict=True)
        except (KeyError, TypeError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            raise ValueError(f"Не удалось загрузить {path}. {error}") from error
        return model.to(self.device).eval(), records, embeddings

    def train_from_jsonl(
        self, dataset_path: str | Path, epochs: int = 20, *, batch_size: int = 32,
    ) -> dict:
        """Обучает энкодер с нуля и сохраняет новую базу после успешного обучения."""
        ADMIN_SESSION.require_admin()
        for name, value in (("epochs", epochs), ("batch_size", batch_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} должен быть положительным целым числом.")
        dataset = Path(dataset_path).expanduser().resolve()
        records, features, targets = [], [], []
        with dataset.open(encoding="utf-8-sig") as source:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Ожидался JSON-объект.")
                    record = _annotation(row, dataset.parent)
                    pixels, _ = _read_image(Path(record["image_path"]))
                    patches, _ = _patch_features(pixels)
                    target = _text_target(record)
                except (OSError, ValueError, RuntimeError) as error:
                    raise ValueError(f"{dataset}, строка {number}. {error}") from error
                records.append(record)
                features.append(patches)
                targets.append(target)
        if not records:
            raise ValueError(f"{dataset}: нет примеров для обучения.")
        inputs, expected = torch.stack(features), torch.stack(targets)
        count = len(records)

        model = BogsonyVisionEncoder().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(epochs):
            epoch_loss = 0.0
            for indices in torch.randperm(count).split(batch_size):
                ADMIN_SESSION.require_admin()
                optimizer.zero_grad(set_to_none=True)
                output = model(inputs[indices].to(self.device))
                target = expected[indices].to(self.device)
                loss = (1 - (output * target).sum(dim=1)).mean()
                loss.backward()
                ADMIN_SESSION.require_admin()
                optimizer.step()
                epoch_loss += loss.detach().item() * indices.numel()

        model.eval()
        with torch.no_grad():
            embeddings = torch.cat([model(batch.to(self.device)).cpu()
                                    for batch in inputs.split(batch_size)])
        if not torch.isfinite(embeddings).all():
            raise RuntimeError("Обучение вернуло неконечные значения.")
        payload = {
            "version": _VERSION, "state_dict": model.state_dict(),
            "records": records, "embeddings": embeddings,
        }
        path = self.checkpoint_path
        with file_lock(self._lock):
            ADMIN_SESSION.require_admin()
            with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
                temporary = Path(output.name)
                try:
                    torch.save(payload, output)
                    output.close()
                    ADMIN_SESSION.require_admin()
                    os.replace(temporary, path)
                finally:
                    output.close()
                    temporary.unlink(missing_ok=True)
            self._state = (model, records, embeddings)
        return {"samples": count, "epochs": epochs, "loss": epoch_loss / count,
                "checkpoint": str(path)}

    @torch.inference_mode()
    def analyze(self, image_path: str | Path, *, top_k: int = 3) -> dict:
        """Возвращает описание по цвету и совпадения с подписями из базы."""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k должен быть положительным целым числом.")
        pixels, (width, height) = _read_image(Path(image_path).expanduser())
        patches, luma = _patch_features(pixels)
        rgb = pixels.mean(dim=(0, 1)).mul(255).round().int().tolist()
        brightness = luma.mean().item()
        contrast = luma.std(unbiased=False).item()
        description = (f"Изображение {width}×{height} px, средний RGB {tuple(rgb)}, "
                       f"яркость {brightness:.0%}, контраст {contrast:.0%}.")
        matches = []
        state = self._state
        if state is not None:
            model, records, embeddings = state
            query = model(patches.unsqueeze(0).to(self.device))[0].cpu()
            scores = (embeddings @ query).clamp(-1, 1)
            values, indices = scores.topk(min(top_k, len(records)))
            for score, index in zip(values.tolist(), indices.tolist()):
                record = records[index]
                matches.append({**record, "labels": record["labels"].copy(), "similarity": score})
            best = matches[0]
            annotation = best["text"] or ", ".join(best["labels"])
            description += f" Ближайший пример — {annotation}."
        return {
            "description": description, "width": width, "height": height, "mean_rgb": rgb,
            "brightness": brightness, "contrast": contrast, "matches": matches,
        }
