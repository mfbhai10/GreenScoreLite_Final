# GreenScoreLite Pipelines Architecture

Here are the diagrams explaining how the two machine learning pipelines are structured and the overall data flow.

## 1. Pipeline 1: File and Function Reference

This diagram illustrates the function call hierarchy and file I/O operations within `src/pipeline1.py`.

```mermaid
flowchart TD
    %% Define styles
    classDef fileNode fill:#f9f,stroke:#333,stroke-width:2px;
    classDef funcNode fill:#bbf,stroke:#333,stroke-width:2px;

    Main["main()"]:::funcNode --> RunTraining["run_training()"]:::funcNode
    
    subgraph "src/pipeline1.py"
        RunTraining --> TrainEval["train_and_evaluate_models()"]:::funcNode
        
        TrainEval --> LoadData["load_training_data()"]:::funcNode
        LoadData -->|Reads| MasterData[/"data/processed/master_dataset.csv"/]:::fileNode
        
        TrainEval --> BuildPipe["build_model_pipeline(estimator)"]:::funcNode
        TrainEval --> CrossVal["cross_validate_model()"]:::funcNode
        TrainEval --> EvalPred["evaluate_predictions()"]:::funcNode
        
        RunTraining --> SaveModel["save_model()"]:::funcNode
        SaveModel -->|Writes| ModelFile[/"models/benchmark_imputation.pkl"/]:::fileNode
        
        RunTraining --> FormatMarkdown["format_results_markdown()"]:::funcNode
        RunTraining -->|Writes| ReportMD[/"reports/pipeline1_results.md"/]:::fileNode
        RunTraining -->|Writes| ReportJSON[/"reports/pipeline1_results.json"/]:::fileNode
    end
```

## 2. Pipeline 2: File and Function Reference

This diagram illustrates the function call hierarchy and file I/O operations within `src/pipeline2.py`.

```mermaid
flowchart TD
    %% Define styles
    classDef fileNode fill:#f9f,stroke:#333,stroke-width:2px;
    classDef funcNode fill:#bbf,stroke:#333,stroke-width:2px;

    Main["main()"]:::funcNode --> RunTraining["run_training()"]:::funcNode
    
    subgraph "src/pipeline2.py"
        RunTraining --> TrainEval["train_and_evaluate_models()"]:::funcNode
        
        TrainEval --> LoadData["load_training_data()"]:::funcNode
        LoadData -->|Reads| AggData[/"data/processed/aggregated_dataset.csv"/]:::fileNode
        
        TrainEval --> BuildPipe["build_model_pipeline(estimator)"]:::funcNode
        TrainEval --> CrossVal["cross_validate_model()"]:::funcNode
        TrainEval --> EvalPred["evaluate_predictions()"]:::funcNode
        
        RunTraining --> SaveModel["save_model()"]:::funcNode
        SaveModel -->|Writes| ModelFile[/"models/greenscore_predictor.pkl"/]:::fileNode
        
        RunTraining --> FormatMarkdown["format_results_markdown()"]:::funcNode
        RunTraining -->|Writes| ReportMD[/"reports/pipeline2_results.md"/]:::fileNode
        RunTraining -->|Writes| ReportJSON[/"reports/pipeline2_results.json"/]:::fileNode
    end
```

## 3. Data Flow: Input, Process, Output

This diagram shows what data enters each pipeline, how it is processed using scikit-learn models, and what predictions it outputs.

```mermaid
flowchart TD
    %% Define styles
    classDef dataNode fill:#dfd,stroke:#333,stroke-width:2px;
    classDef processNode fill:#ffe4b5,stroke:#333,stroke-width:2px;

    %% Pipeline 1 Flow
    subgraph Pipeline 1: Benchmark Imputation Model
        direction TB
        In1["Input:\n• Algorithm\n• Execution Method"]:::dataNode --> Proc1["Process:\n1. OneHotEncode categorical inputs\n2. Train MultiOutput Regressors\n(Ridge, KNN, RandomForest, etc.)\n3. Select Best Model (R²)"]:::processNode
        Proc1 --> Out1["Output Predictions:\n• Energy\n• Time\n• Carbon"]:::dataNode
    end

    %% Pipeline 2 Flow
    subgraph Pipeline 2: GreenScore Prediction Model
        direction TB
        In2["Input:\n• Energy\n• Time\n• Carbon"]:::dataNode --> Proc2["Process:\n1. StandardScaler numerical inputs\n2. Train Regressors\n(Linear, Ridge, ElasticNet, etc.)\n3. Select Best Model (R²)"]:::processNode
        Proc2 --> Out2["Output Prediction:\n• GreenScore"]:::dataNode
    end

    %% Connect the two pipelines
    Out1 -.->|Outputs from Pipeline 1 can be used\nas Inputs for Pipeline 2 during inference| In2
```
