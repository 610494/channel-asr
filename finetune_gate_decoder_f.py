import argparse
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import evaluate
import psutil
import torch
from datasets import DatasetDict, load_dataset, load_from_disk
# WhisperEncoderAdapter is add by meself
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback,
                          WhisperFeatureExtractor, WhisperProcessor, WhisperTokenizer)
from modeling_whisper import WhisperForAdapter, WhisperGateForConditionalGeneration


class SubLossLoggingCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            # 把 model 的 sub-loss 加進來
            # 注意：Trainer 預設 log dict 來自 loss.item()，要從 state 或自定義 outputs 抓
            if (
                hasattr(state, "last_model_outputs")
                and state.last_model_outputs is not None
            ):
                outputs = state.last_model_outputs
                if "loss_asr" in outputs and "loss_gate" in outputs:
                    logs["loss_asr"] = outputs["loss_asr"].item()
                    logs["loss_gate"] = outputs["loss_gate"].item()


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def memory_usage():
    # 獲取當前進程的記憶體使用情況
    process = psutil.Process()
    memory_info = process.memory_info()

    # 已經使用的記憶體 (以字節為單位)
    used_memory = memory_info.rss  # 常駐集大小 (Resident Set Size)

    # 獲取系統總記憶體
    virtual_memory = psutil.virtual_memory()
    total_memory = virtual_memory.total  # 系統總記憶體 (以字節為單位)

    # 返回記憶體使用比例
    return f"{used_memory / (1024**2):.2f} MB / {total_memory / (1024**2):.2f} MB"


def main(args):
    # Set random seed for reproducibility
    os.environ["WANDB_PROJECT"] = "ASR_gate"
    torch.cuda.manual_seed(42)

    # load dataset
    dataset = DatasetDict()

    # dataset['train'] = load_dataset(args.data, split='train')
    dataset["train"] = load_dataset(args.data, split="train")
    dataset["valid"] = load_dataset(args.data, split="valid")

    dataset = dataset.remove_columns(["id", "stem", "duration"])

    # cache_path = "finetune_multi_channel_selected_except_webcam.cache"
    # cache_path = "finetune_multi_channel_except_webcam.cache"
    # cache_path = "finetune_adapter_decoder_H8x.cache"

    if args.data == "formospeech/tat_asr_aligned":
        cache_path = f"finetune_adapter_decoder_tat_{args.training_channel}.cache"
    elif args.training_channel in ("android" "condenser" "H8x" "H8y" "iOS" "lavalier" "PCmic"):
        cache_path = f"finetune_adapter_decoder_{args.training_channel}.cache"
    elif args.training_channel == "multi_except_webcam":
        cache_path = "finetune_multi_channel_except_webcam.cache"
    elif args.training_channel == "multi_except_webcam_selected":
        cache_path = "finetune_multi_channel_selected_except_webcam.cache"

    if os.path.exists(cache_path):
        print(f"Loading dataset from cache: {cache_path}")
        dataset = load_from_disk(cache_path)
    else:
        print("Cache not found, filtering dataset...")

        # 假設 dataset 是已經載入的 DatasetDict，並有 'train' 和 'valid'
        dataset["train"] = dataset["train"].filter(
            lambda x: x["channel"] == args.training_channel,
            num_proc=args.num_proc,
            batch_size=args.filter_batch_size,
        )
        dataset["valid"] = dataset["valid"].filter(
            lambda x: x["channel"] == args.testing_channel,
            num_proc=args.num_proc,
            batch_size=args.filter_batch_size,
        )

        # # 儲存過濾後的資料集
        dataset.save_to_disk(cache_path)
        print(f"Dataset saved to cache: {cache_path}")

    # print(f"len(dataset['train']): {dataset['train']}")
    # input("finish filter")
    # load the processor
    # print(f'args.ori_model: {args.ori_model}')
    # input("")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.ori_model)
    tokenizer = WhisperTokenizer.from_pretrained(args.ori_model, task="transcribe")
    processor = WhisperProcessor.from_pretrained(args.ori_model, task="transcribe")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = "cpu"
    # print(f'device: {device}')

    adapter_model = WhisperForAdapter.from_pretrained(args.channel_enc_path)
    if args.check_point_dir is not None:
        model = WhisperGateForConditionalGeneration.from_pretrained(args.check_point_dir)
    else:
        if args.ori_model_path is not None:
            # print(f'ori_model_path: {args.ori_model_path}')
            # input("")
            model = (
                WhisperGateForConditionalGeneration.from_pretrained_with_original_weights(
                    args.ori_model_path,
                    use_residual_after_gate=args.use_residual,
                    gate_dim=args.gate_dim,
                    return_gate=args.gate_smoth,
                    gate_alpha=args.gate_alpha,
                    is_avg=args.gate_avg,
                    gate_kernel_size=args.gate_kernel_size,
                    use_cross_attn=args.use_cross_attn,
                    cross_attn_heads=args.cross_attn_heads,
                    smooth_type=args.smooth_type
                )
            )
        else:
            model = (
                WhisperGateForConditionalGeneration.from_pretrained_with_original_weights(
                    args.ori_model,
                    use_residual_after_gate=args.use_residual,
                    gate_dim=args.gate_dim,
                    return_gate=args.gate_smoth,
                    gate_alpha=args.gate_alpha,
                    gate_avg=args.gate_avg,
                    gate_kernel_size=atgs.gate_kernel_size,
                    use_cross_attn=args.use_cross_attn,
                    cross_attn_heads=args.cross_attn_heads
                )
            )
    # print(f'load channel_encoder')
    # input("")
    # error when model.model.encoder init with large
    # model.model.encoder.channel_encoder.load_state_dict(
    #     adapter_model.encoder.state_dict()
    # )
    model.model.encoder.channel_encoder = adapter_model.encoder

    # model.use_residual_after_gate = args.use_residual
    # print(f'load channel_encoder fin')

    if args.freeze_type == "freeze":
        model.model.freeze_encoder()
    elif args.freeze_type == "freeze_channel_enc":
        model.model.freeze_channel_encoder()
    elif args.freeze_type == "freeze_expect_gate":
        model.model.freeze_except_gate()
    elif args.freeze_type == "freeze_except_gate_and_extra":
        model.model.freeze_except_gate_and_extra()
    elif args.freeze_type == "freeze_except_ca":
        model.model.freeze_except_ca()

    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    def prepare_dataset(batch):
        # print(f'batch: {batch}')
        # print(f'len(batch["text"]): {len(batch["text"])}')
        # print(f"len(batch['audio']]): {len(batch['audio'])}")

        # print(f'type(batch): {type(batch)}')
        # 處理批次中的 audio 和 text
        audio_arrays = [audio["array"] for audio in batch["audio"]]
        sampling_rates = [audio["sampling_rate"] for audio in batch["audio"]]

        # 特徵提取（對整個批次）
        batch["input_features"] = feature_extractor(
            audio_arrays,
            sampling_rate=sampling_rates[0],
            device=device,  # 假設所有音頻的 sampling_rate 一致
        ).input_features

        # 標籤生成（對整個批次）
        batch["labels"] = tokenizer(
            batch["text"], padding=True, truncation=True
        ).input_ids
        # print(f"batch['labels']: {batch['labels']}")

        return batch

    # print(f"dataset['train'].column_names: {dataset['train'].column_names}")
    # input("")
    # dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names['train'], num_proc=1, batched=True, batch_size=1000)
    dataset = dataset.map(
        prepare_dataset,
        remove_columns=dataset["train"].column_names,
        num_proc=1,
        batched=True,
        batch_size=512,
        # load_from_cache_file=False,
        # cache_file_name='/workspace/.cache/huggingface/datasets/formospeech___hat_asr_aligned/default/0.0.0/ec7a471f9d20d3971e9a65c1c33557defc24c4f1/cache-72c25884f757bf2b.arrow'
    )

    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        processor: Any
        decoder_start_token_id: int

        def __call__(
            self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
        ) -> Dict[str, torch.Tensor]:
            input_features = [
                {"input_features": feature["input_features"]} for feature in features
            ]
            batch = self.processor.feature_extractor.pad(
                input_features, return_tensors="pt"
            )
            # print(f'feature: {features}')
            # input("")
            label_features = [{"input_ids": feature["labels"]} for feature in features]
            labels_batch = self.processor.tokenizer.pad(
                label_features, return_tensors="pt"
            )
            labels = labels_batch["input_ids"].masked_fill(
                labels_batch.attention_mask.ne(1), -100
            )
            if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
                labels = labels[:, 1:]
            batch["labels"] = labels
            # print(f"after padding, batch['labels']: {batch['labels']}")
            # print(f"after padding, batch['labels'].shape: {batch['labels'].shape}")
            # print(f'batch["input_features"].requires_grad: {batch["input_features"].requires_grad}')
            # False
            return batch

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    metric = evaluate.load("cer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        cer = 100 * metric.compute(predictions=pred_str, references=label_str)
        return {"cer": cer}

    # set training arguments
    dataset_size = len(dataset["train"])
    # print(f'dataset_size: {dataset_size}')
    steps_per_epoch = dataset_size // args.train_batch_size
    max_steps = steps_per_epoch * args.num_epochs
    warmup_steps = max_steps // 10
    logging_steps = max_steps // 200
    # # for test
    # logging_steps = max_steps // 2
    # print(f'logging_steps: {logging_steps}')
    # print(f'max_steps: {max_steps}')
    # input("")

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.learning_rate,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        gradient_checkpointing=True,
        fp16=True,
        eval_strategy="steps",
        per_device_eval_batch_size=args.test_batch_size,
        predict_with_generate=True,
        generation_max_length=225,
        # save_steps=steps_per_epoch,
        # eval_steps=steps_per_epoch,
        logging_steps=logging_steps,
        save_steps=steps_per_epoch,
        eval_steps=steps_per_epoch,
        # eval_steps=1,
        # logging_steps=1,
        report_to=["wandb"],
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        dataloader_num_workers=4,
        dataloader_prefetch_factor=2,  # 每個 worker 預取 batch 數
        # no_cuda=True,
        # push_to_hub=True,
    )

    # print(f"dataset['train'][0]: {dataset['train'][0]}")

    # train the model
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["valid"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=processor.feature_extractor,
        callbacks=[SubLossLoggingCallback],
    )

    if args.check_point_dir is not None:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # push the model to Hugging Face Hub
    # kwargs = {
    #     'dataset_tags': 'formospeech/tat_asr_aligned',
    #     'dataset': 'TAT ASR Aligned',
    #     'dataset_args': 'config: taiwanese, split: test',
    #     'language': 'zh',
    #     'model_name': 'Whisper Tiny Taiwanese Condenser',
    #     'finetuned_from': 'openai/whisper-tiny',
    #     'tasks': 'automatic-speech-recognition',
    # }
    # trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_batch_size", type=int, required=True)
    parser.add_argument("--test_batch_size", type=int, required=True)
    parser.add_argument("--num_epochs", type=int, required=True)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--data", type=str, default="formospeech/hat_asr_aligned")
    parser.add_argument("--testing_channel", type=str, default="condenser")
    parser.add_argument("--num_proc", type=int, default=8)
    parser.add_argument("--channel_enc_path", type=str, required=True)
    parser.add_argument("--ori_model_path", type=str, default=None)
    parser.add_argument("--training_channel", type=str, default="condenser")
    parser.add_argument("--filter_batch_size", type=int, default=256)
    parser.add_argument("--freeze_type", type=str, default="freeze_channel_enc")
    parser.add_argument("--ori_model", type=str, default="openai/whisper-small")
    parser.add_argument("--check_point_dir", type=str, default=None)
    parser.add_argument(
        "--use_residual",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Enable residual fusion (main + gate*clean). Default is False.",
    )
    parser.add_argument("--gate_dim", type=int, default=-1)
    parser.add_argument("--gate_smoth", type=str2bool, default=False)
    parser.add_argument("--gate_avg", type=str2bool, default=False)
    parser.add_argument("--gate_alpha", type=float, default=0.0)
    parser.add_argument("--gate_kernel_size", type=int, default=1)
    parser.add_argument("--use_cross_attn", type=str2bool, default=False)
    parser.add_argument("--cross_attn_heads", type=int, default=8)
    parser.add_argument("--smooth_type", type=str, default="l1")
    

    args = parser.parse_args()
    main(args)
