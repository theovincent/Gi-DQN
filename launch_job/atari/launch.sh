# Hyperparameters of IQN from Dopamine (implicit_quantile.gin) and i-DQN (parameters.json), with n = 1 as in i-DQN
LEARNING_RATE=5e-5  # 6.25e-5 for C51 | 5e-5 for IQN
SHARED_ARGS="--replay_buffer_capacity 1_000_000 --batch_size 32 --gamma 0.99 --horizon 27_000 \
    --n_initial_samples 20_000 --epsilon_end 0.01 --epsilon_duration 250_000 --learning_rate $LEARNING_RATE"

GAME="Breakout"
UPDATE_TO_DATA=0.25  # 0.03125 0.25 4
ARCHITECTURE_TYPE="cnn"  # cnn impala
GAP=0 # 0 1
UPDATE_HORIZON=1  # 1 3
PER=0  # 0 1
LAYER_NORM=0  # 0 1
TARGET_UPDATE_PERIOD=8000
LINEAR_HEADS=1 # 0 1
WEIGHT_DECAY=1
N_BELLMAN_ITERATIONS=5
DISABLE_WANDB=0 # 0 1
MIN_VALUE=-10
MAX_VALUE=10
N_QUANTILES=64  # N = N'
N_QUANTILES_POLICY=32  # K

PLATFORM="cluster/cluster"  # cluster/cluster local/local pegasus/cluster

if [ $ARCHITECTURE_TYPE == "cnn" ]
then
    SHARED_ARGS="$SHARED_ARGS --features 32 64 64 512"
else
    SHARED_ARGS="$SHARED_ARGS --features 16 32 32 512"
fi
if [ $UPDATE_TO_DATA == 4 ]
then
    SHARED_ARGS="$SHARED_ARGS --n_epochs 20 --n_training_steps_per_epoch 80_000"
else
    SHARED_ARGS="$SHARED_ARGS --n_epochs 100 --n_training_steps_per_epoch 250_000"
fi
if [ $GAP == 1 ]
then
    SHARED_ARGS="$SHARED_ARGS --gap"
    ADDGAP="+GAP"
fi
if [ $PER == 1 ]
then
    SHARED_ARGS="$SHARED_ARGS --per"
    ADDPER="+PER"
fi
if [ $LAYER_NORM == 1 ]
then
    SHARED_ARGS="$SHARED_ARGS --layer_norm"
fi
if [ $DISABLE_WANDB == 1 ]
then
    SHARED_ARGS="$SHARED_ARGS --disable_wandb"
fi

SHARED_ARGS="$SHARED_ARGS --target_update_period $TARGET_UPDATE_PERIOD --architecture_type $ARCHITECTURE_TYPE \
    --update_to_data $UPDATE_TO_DATA --update_horizon $UPDATE_HORIZON"
DISTRIBUTIONAL_ARGS="--min_value $MIN_VALUE --max_value $MAX_VALUE"
SHARED_NAME="LN${LAYER_NORM}_${ARCHITECTURE_TYPE}${ADDGAP}${ADDPER}_UTD${UPDATE_TO_DATA}_NSTEP${UPDATE_HORIZON}"

C51_ARGS="--experiment_name KL_${SHARED_NAME}_T${TARGET_UPDATE_PERIOD}_${GAME}"
#launch_job/atari/${PLATFORM}_c51.sh --first_seed 1 --last_seed 3 --n_parallel_seeds 3 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $C51_ARGS
#launch_job/atari/${PLATFORM}_c51.sh --first_seed 4 --last_seed 5 --n_parallel_seeds 2 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $C51_ARGS

IQN_ARGS="--experiment_name QR_${SHARED_NAME}_T${TARGET_UPDATE_PERIOD}_${GAME} --n_quantiles $N_QUANTILES --n_quantiles_policy $N_QUANTILES_POLICY"
launch_job/atari/${PLATFORM}_iqn.sh --first_seed 1 --last_seed 3 --n_parallel_seeds 3 $SHARED_ARGS $IQN_ARGS
launch_job/atari/${PLATFORM}_iqn.sh --first_seed 4 --last_seed 5 --n_parallel_seeds 2 $SHARED_ARGS $IQN_ARGS

# C51RC_ARGS="--experiment_name KL_WD${WEIGHT_DECAY}_${SHARED_NAME}_${GAME} --weight_decay $WEIGHT_DECAY"
# launch_job/atari/${PLATFORM}_c51rc.sh --first_seed 1 --last_seed 3 --n_parallel_seeds 3 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $C51RC_ARGS
# launch_job/atari/${PLATFORM}_c51rc.sh --first_seed 4 --last_seed 5 --n_parallel_seeds 2 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $C51RC_ARGS

# IC51_ARGS="--experiment_name KL_K${N_BELLMAN_ITERATIONS}_${SHARED_NAME}_T${TARGET_UPDATE_PERIOD}_${GAME} --n_bellman_iterations $N_BELLMAN_ITERATIONS"
# launch_job/atari/${PLATFORM}_ic51.sh --first_seed 1 --last_seed 3 --n_parallel_seeds 3 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $IC51_ARGS
# launch_job/atari/${PLATFORM}_ic51.sh --first_seed 4 --last_seed 5 --n_parallel_seeds 2 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $IC51_ARGS

# GIC51_ARGS="--n_bellman_iterations $N_BELLMAN_ITERATIONS --weight_decay $WEIGHT_DECAY --experiment_name KL_K${N_BELLMAN_ITERATIONS}_WD${WEIGHT_DECAY}_${SHARED_NAME}_T${TARGET_UPDATE_PERIOD}_${GAME}"
# launch_job/atari/${PLATFORM}_gic51.sh --first_seed 1 --last_seed 3 --n_parallel_seeds 3 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $GIC51_ARGS
# launch_job/atari/${PLATFORM}_gic51.sh --first_seed 4 --last_seed 5 --n_parallel_seeds 2 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $GIC51_ARGS


# ------- Shared Architectures ----------
if [ $LINEAR_HEADS == 1 ]
then
    SHARED_ARGS="$SHARED_ARGS --linear_heads"
    SHARED_NAME="${SHARED_NAME}_LINEAR"
fi
C51RCSHARED_ARGS="--experiment_name KL_WD${WEIGHT_DECAY}_${SHARED_NAME}_${GAME} --weight_decay $WEIGHT_DECAY"
#launch_job/atari/${PLATFORM}_c51rcshared.sh --first_seed 1 --last_seed 3 --n_parallel_seeds 3 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $C51RCSHARED_ARGS
#launch_job/atari/${PLATFORM}_c51rcshared.sh --first_seed 4 --last_seed 5 --n_parallel_seeds 2 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $C51RCSHARED_ARGS

IC51SHARED_ARGS="--experiment_name KL_K${N_BELLMAN_ITERATIONS}_${SHARED_NAME}_T${TARGET_UPDATE_PERIOD}_${GAME} --n_bellman_iterations $N_BELLMAN_ITERATIONS"
#launch_job/atari/${PLATFORM}_ic51shared.sh --first_seed 1 --last_seed 3 --n_parallel_seeds 3 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $IC51SHARED_ARGS
#launch_job/atari/${PLATFORM}_ic51shared.sh --first_seed 4 --last_seed 5 --n_parallel_seeds 2 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $IC51SHARED_ARGS

GIC51SHARED_ARGS="--n_bellman_iterations $N_BELLMAN_ITERATIONS --weight_decay $WEIGHT_DECAY --experiment_name KL_K${N_BELLMAN_ITERATIONS}_WD${WEIGHT_DECAY}_${SHARED_NAME}_T${TARGET_UPDATE_PERIOD}_${GAME}"
#launch_job/atari/${PLATFORM}_gic51shared.sh --first_seed 1 --last_seed 3 --n_parallel_seeds 3 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $GIC51SHARED_ARGS
#launch_job/atari/${PLATFORM}_gic51shared.sh --first_seed 4 --last_seed 5 --n_parallel_seeds 2 $SHARED_ARGS $DISTRIBUTIONAL_ARGS $GIC51SHARED_ARGS
