export CUDA_VISIBLE_DEVICES=2

TRAIN_BATCH_SIZE=192
TEST_BATCH_SIZE=64
NUM_EPOCHS=3
LEARNING_RATE=1e-4
# training_channel='H8x'
# training_channel='lavalier'
use_residual='true'
training_channel='multi_except_webcam_selected'
channel_enc_path='/share/nas169/wago/Sandwich/results/adapter-whisper-small_hat_webcam/checkpoint-63906'
freeze_type='freeze_expect_gate'
# freeze_type='freeze_expect_gate'
# freeze_type='freeze_channel_enc'
gate_dim=-1
ori_model_path='results/gate-whisper-small_hat_multi_except_webcam_selected_batch-process_decoder__encoder_freeze_channel_enc/checkpoint-3477'

OUTPUT_DIR=./results/gate-whisper-small_hat_"${training_channel}_batch-process"_freeze_"$freeze_type"_use_residual_"$use_residual"_gate_dim"_$gate_dim"_ori_model_path_"$ori_model_path"

python finetune_gate_decoder_f.py \
  --train_batch_size $TRAIN_BATCH_SIZE \
  --test_batch_size $TEST_BATCH_SIZE \
  --num_epochs $NUM_EPOCHS \
  --learning_rate $LEARNING_RATE \
  --output_dir $OUTPUT_DIR \
  --training_channel "$training_channel" \
  --num_proc 8 \
  --filter_batch_size 128 \
  --channel_enc_path $channel_enc_path \
  --use_residual "$use_residual" \
  --gate_dim "$gate_dim" \
  --freeze_type "$freeze_type" \
  --ori_model_path "$ori_model_path"
  # maybe should smaller
