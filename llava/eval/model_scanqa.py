"""Video-3D LLM ScanQA inference, adapted for ReMiC. See LICENSE."""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def preprocess_qwen(sources, tokenizer, has_image=False, max_len=2048,
                    system_message="You are a helpful assistant."):
    import torch
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX

    start, end = tokenizer.additional_special_tokens_ids
    newline = tokenizer("\n").input_ids
    tokens = [start] + tokenizer("system").input_ids + newline
    tokens += tokenizer(system_message).input_ids + [end] + newline
    roles = {"human": "<|im_start|>user", "gpt": "<|im_start|>assistant"}
    messages = sources if sources[0]["from"] == "human" else sources[1:]
    for message in messages:
        tokens += tokenizer(roles[message["from"]]).input_ids + newline
        value = message["value"]
        if value is None:
            continue
        pieces = value.split(DEFAULT_IMAGE_TOKEN) if has_image else [value]
        for index, piece in enumerate(pieces):
            if index:
                tokens += [IMAGE_TOKEN_INDEX] + newline
            tokens += tokenizer(piece).input_ids
        tokens += [end] + newline
    return torch.tensor([tokens], dtype=torch.long)


def infer_shard(questions, args, output_path):
    import torch
    from tqdm import tqdm
    from llava.conversation import SeparatorStyle, conv_templates
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from llava.video_utils import VideoProcessor, merge_video_dict

    disable_torch_init()
    config = {}
    if args.lora_path:
        from transformers import AutoConfig
        config.update(AutoConfig.from_pretrained(args.lora_path).to_dict())
    elif args.overwrite_cfg:
        config.update(tie_word_embeddings=False, use_cache=True, vocab_size=151649)
    if args.remic_keep_ratio is not None:
        config.update(remic_keep_ratio=args.remic_keep_ratio, mm_newline_position="grid")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    device_map = {"": 0} if args.remic_keep_ratio is not None else "auto"
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, args.model_base, model_name, overwrite_config=config, device_map=device_map)
    if args.remic_keep_ratio is not None and getattr(model.config, "remic_keep_ratio", None) != args.remic_keep_ratio:
        raise RuntimeError("The checkpoint loader did not apply the requested ReMiC ratio")
    if args.lora_path:
        from peft import PeftModel
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.lora_path)
        model.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(model, args.lora_path, adapter_name="lora").merge_and_unload()
        model.load_state_dict(torch.load(Path(args.lora_path) / "non_lora_trainables.bin"), strict=False)
    model.eval()

    processor = VideoProcessor(video_folder=args.video_folder, annotation_dir=args.embodiedscan_folder,
                               frame_sampling_strategy=args.frame_sampling_strategy)
    template = conv_templates[args.conv_mode]
    separator = template.sep2 if template.sep_style == SeparatorStyle.TWO else template.sep
    with open(output_path, "x", encoding="utf-8") as output, torch.inference_mode():
        for item in tqdm(questions):
            question = item["conversations"][0]
            input_ids = preprocess_qwen([question, {"from": "gpt", "value": None}],
                                        tokenizer, has_image=True).to(model.device)
            scene = processor.process_3d_video(item["video"], image_processor,
                                               force_sample=args.force_sample,
                                               frames_upbound=args.max_frame_num)
            scene = merge_video_dict([scene])
            images = scene.pop("images").half().to(model.device)
            scene = {key: value.half().to(model.device) for key, value in scene.items()}
            generated = model.generate(input_ids, images=images, modalities="video", video_dict=scene,
                                       do_sample=args.temperature > 0, temperature=args.temperature,
                                       top_p=args.top_p, num_beams=args.num_beams,
                                       max_new_tokens=512, use_cache=True)
            answer = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
            if separator and answer.endswith(separator):
                answer = answer[:-len(separator)].strip()
            row = dict(dataset=item["metadata"]["dataset"], sample_id=item["id"],
                       prompt=args.extra_prompt + question["value"], pred_response=answer,
                       gt_response=item["conversations"][1]["value"], model_id=model_name,
                       question_type=item["metadata"]["question_type"])
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(args):
    with Path(args.question_file).expanduser().open(encoding="utf-8") as stream:
        questions = json.load(stream)
    if args.test_size is not None:
        questions = questions[:args.test_size]
    answer_file = Path(args.answer_file).expanduser().absolute()
    if answer_file.exists():
        raise FileExistsError(f"Choose a new answer file: {answer_file}")
    if not questions:
        raise ValueError("The question file is empty")
    workers = min(args.n_gpu, len(questions))
    answer_file.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=answer_file.parent) as directory:
        shards = [Path(directory) / f"{rank}.jsonl" for rank in range(workers)]
        if workers == 1:
            completed = shards[0]
            infer_shard(questions, args, completed)
        else:
            import ray
            ray.init()
            try:
                worker = ray.remote(num_gpus=1)(infer_shard)
                batches = [questions[i * len(questions) // workers:(i + 1) * len(questions) // workers]
                           for i in range(workers)]
                ray.get([worker.remote(batch, args, shard) for batch, shard in zip(batches, shards)])
            finally:
                ray.shutdown()
            completed = Path(directory) / "predictions.jsonl"
            with completed.open("xb") as output:
                for shard in shards:
                    with shard.open("rb") as stream:
                        shutil.copyfileobj(stream, output)
        if os.name == "nt":
            os.rename(completed, answer_file)
        else:
            os.link(completed, answer_file)
    print(f"Wrote {len(questions)} predictions to {answer_file}")


def boolean(value):
    options = {"true": True, "false": False, "1": True, "0": False}
    if value.lower() not in options:
        raise argparse.ArgumentTypeError("expected true or false")
    return options[value.lower()]


def main():
    parser = argparse.ArgumentParser(description="Run Video-3D LLM on ScanQA.")
    parser.add_argument("--model-path", default="facebook/opt-350m")
    parser.add_argument("--model-base")
    parser.add_argument("--video-folder", default="data")
    parser.add_argument("--embodiedscan-folder", default="data/embodiedscan")
    parser.add_argument("--question-file", default="tables/question.jsonl")
    parser.add_argument("--answer-file", default="answer.jsonl")
    parser.add_argument("--extra-prompt", default="The video captures 3D spatial information of a scene. "
                        "Please focus on the spatial relationships in the video and answer the following questions.\n")
    parser.add_argument("--conv-mode", default="qwen_1_5")
    parser.add_argument("--n_gpu", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.)
    parser.add_argument("--top_p", type=float)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--test_size", type=int, default=None)
    parser.add_argument("--max_frame_num", type=int, default=32)
    parser.add_argument("--frame_sampling_strategy", default="uniform")
    parser.add_argument("--force_sample", type=boolean, default=True)
    parser.add_argument("--overwrite_cfg", type=boolean, default=False)
    parser.add_argument("--lora-path")
    parser.add_argument("--remic-keep-ratio", type=float, help="Fraction of original visual tokens to retain.")
    args = parser.parse_args()
    if args.n_gpu < 1:
        parser.error("--n_gpu must be positive")
    if args.test_size is not None and args.test_size < 1:
        parser.error("--test_size must be positive")
    if args.remic_keep_ratio is not None and not 0 < args.remic_keep_ratio <= 1:
        parser.error("--remic-keep-ratio must be in (0, 1]")
    run(args)


if __name__ == "__main__":
    main()
