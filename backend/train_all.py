import sys
from app.training.trainer import train_and_register_model

def main():
    models = ['baseline', 'linear_reg', 'random_forest', 'xgboost', 'lightgbm', 'ensemble']
    print('Starting pre-training of models...', flush=True)
    for m in models:
        try:
            print(f"Training model: {m}...", flush=True)
            train_and_register_model(model_type=m, run_hpo=False, dataset_mode='synthetic')
        except Exception as e:
            print(f"Failed to train model {m}: {e}", file=sys.stderr, flush=True)
            sys.exit(1)
    print('Pre-training complete. All models registered successfully!', flush=True)

if __name__ == '__main__':
    main()
