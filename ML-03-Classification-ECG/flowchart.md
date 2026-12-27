
# ECG Classification Flowchart

```mermaid
flowchart TD
    A([Start]) --> B[Load ECG Dataset]
    B --> C[Data Inspection]
    C --> D[Check Missing Values and Duplicates]
    D --> E[Data Preparation]
    E --> F[Separate Features and Labels]

    F --> G[Train Normal Decision Tree]
    F --> H[Train Balanced Decision Tree]

    G --> I[Test with Testing Dataset]
    H --> I

    I --> J[Evaluate Accuracy Precision Recall F1-score]
    J --> K[Compare Model Performance]
    K --> L[Summarize Results]
    L --> M([End])
```
