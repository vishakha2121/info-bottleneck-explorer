# Neural Network Information Bottleneck Analyzer
### Understanding Information Compression and Representation Learning During Neural Network Training

<p align="center">

  **An Interactive Research and Visualization Platform for Neural Network Information Theory**

  Track how neural networks learn, compress information, and develop meaningful representations throughout the training process.

</p>

---

## 1. Project Overview

The **Neural Network Information Bottleneck Analyzer (Info Bottleneck Explorer)** is a full-stack research-oriented platform designed to investigate information compression and representation learning inside neural networks during training.

The platform uses Information Bottleneck (IB) theory to analyze how neural networks transform input data into meaningful internal representations that help predict target outputs.

Traditional machine learning dashboards primarily focus on metrics such as training loss, validation loss, and accuracy. However, these metrics do not directly explain how information flows through hidden neural network layers.

This project addresses that limitation by tracking two important information-theoretic quantities:

- **I(X;T):** Mutual information between the input variable and an internal hidden representation.
- **I(T;Y):** Mutual information between the hidden representation and the target output.

By tracking these values across training epochs, the application provides an interactive Information Plane visualization that helps users investigate how neural network representations evolve.

The platform also integrates Google's Gemini API to generate AI-assisted interpretations of training metrics and information compression patterns.

The complete application combines:

- Neural network training using PyTorch.
- Mutual Information estimation.
- Information Plane visualization.
- Real-time training monitoring.
- Experiment management and comparison.
- Persistent experiment storage using SQLite.
- AI-powered analytical insights using Gemini.
- Interactive React-based research dashboard.

---

## 2. Problem Statement

Deep learning models learn complex representations from input data through multiple hidden layers.

However, understanding what happens inside these layers during training is challenging.

Some important research questions include:

1. How does a neural network learn useful representations?
2. Does the network preserve relevant information from the input?
3. Does the network discard irrelevant information?
4. How does mutual information change throughout training?
5. What is the relationship between information compression and predictive performance?
6. How do different network architectures influence representation learning?

Traditional training metrics alone cannot fully answer these questions.

The Neural Network Information Bottleneck Analyzer provides a visual and analytical environment to investigate these questions using information-theoretic measurements.

---

## 3. Research Objectives

The primary objectives are:

1. Implement neural networks capable of training on small datasets.
2. Estimate mutual information between input data and hidden representations.
3. Estimate mutual information between hidden representations and target labels.
4. Track information-theoretic measurements across training epochs.
5. Visualize representation learning through an Information Plane.
6. Compare different training experiments and network configurations.
7. Store experiment configurations, training runs, and metrics.
8. Integrate Gemini API for AI-assisted interpretation.
9. Build an interactive research dashboard for analyzing neural network behavior.
10. Support CPU-based experimentation without requiring dedicated GPU hardware.

---

## 4. Understanding Information Bottleneck Theory

Information Bottleneck theory provides a framework for understanding how a model learns compressed representations of input information while preserving information useful for predicting an output.

Consider three variables:

- **X:** Original input data.
- **T:** Internal representation learned by a neural network.
- **Y:** Target output or label.

The objective is to learn a representation T that retains information relevant to Y while reducing unnecessary information about X.

### 4.1 Mutual Information I(X;T)

Mutual information between the input and hidden representation measures how much information the representation retains about the original input.

\[
I(X;T)=\sum_{x,t}p(x,t)
\log\frac{p(x,t)}{p(x)p(t)}
\]

Interpretation:

- Higher values indicate more information about the input is retained.
- Lower values may indicate that the representation contains less information about the original input.
- Changes during training can help investigate information compression.

### 4.2 Mutual Information I(T;Y)

Mutual information between the hidden representation and target output measures how much information the representation contains about the prediction target.

\[
I(T;Y)=\sum_{t,y}p(t,y)
\log\frac{p(t,y)}{p(t)p(y)}
\]

Interpretation:

- Higher values indicate a stronger statistical relationship between the representation and target.
- Lower values indicate less information about the target is captured.
- Increasing values may indicate that the network is learning more predictive representations.

### 4.3 Information Bottleneck Objective

The Information Bottleneck objective can be expressed as:

\[
\mathcal{L}_{IB}=I(X;T)-\beta I(T;Y)
\]

Where:

- \(I(X;T)\) represents retained input information.
- \(I(T;Y)\) represents predictive information.
- \(\beta\) controls the trade-off between compression and prediction.

The objective encourages representations that discard unnecessary input information while preserving information useful for prediction.

### 4.4 Information Plane

The Information Plane is the primary visualization of this project.

It plots:

- X-axis: I(X;T)
- Y-axis: I(T;Y)

Each point represents the estimated information quantities at a particular training epoch.

The visualization helps investigate how representations evolve during training.

**Important research note:** The fitting and compression behavior described by Information Bottleneck research is not guaranteed to occur in every neural network or dataset. Observed patterns depend on architecture, activation functions, dataset characteristics, estimator choice, and training configuration.

---

## 5. Key Features

### 5.1 Neural Network Training

- Train neural networks using PyTorch.
- Support configurable hidden layers.
- Configure neurons per layer.
- Select activation functions.
- Configure learning rate and batch size.
- Set the number of training epochs.
- Support CPU-based training.
- Experiment with MNIST subsets and synthetic datasets.

### 5.2 Mutual Information Estimation

The application provides a modular mutual information estimation system.

Supported estimation approaches:

**Binning-Based Estimation**
- Discretizes continuous representations.
- Estimates joint and marginal probability distributions.
- Calculates mutual information from the estimated distributions.
- Suitable for lightweight CPU-based experimentation.

**MINE (Mutual Information Neural Estimation)**
- Uses a neural estimator to approximate mutual information.
- Provides an alternative approach for continuous representations.
- Can be computationally more expensive than binning-based estimation.

The estimator is designed to be extensible so additional information-theoretic methods can be incorporated.

### 5.3 Information Plane Visualization

The Information Plane is the central component of the application.

Features include:

- Interactive scatter plot.
- I(X;T) versus I(T;Y).
- Epoch-wise representation tracking.
- Training progression visualization.
- Hover-based metric inspection.
- Visual comparison between experiments.
- Historical metric exploration.

### 5.4 Training Monitoring

Monitor model training through an interactive dashboard.

Track:

- Current epoch.
- Total epochs.
- Training loss.
- Validation loss, when validation is configured.
- Training accuracy.
- Validation accuracy, when available.
- I(X;T).
- I(T;Y).
- Training status.
- Experiment execution progress.

### 5.5 Experiment Management

- Create new experiments.
- Configure network architecture.
- Save experiment configurations.
- View previous experiments.
- Review training history.
- Delete experiments.
- Compare multiple experiments.

### 5.6 Gemini AI Insights

The application integrates Google's Gemini API to generate AI-assisted interpretations of training metrics.

The AI Insights module can:

- Summarize mutual information trends.
- Interpret Information Plane movement.
- Explain changes in I(X;T).
- Explain changes in I(T;Y).
- Highlight possible representation-learning patterns.
- Identify unusual metric behavior.
- Suggest areas for further experimentation.

Gemini receives relevant experiment summaries and metric information rather than directly controlling the neural network training process.

AI-generated interpretations are advisory and should be evaluated against the actual measurements.

### 5.7 Persistent Database

SQLite stores:

- Experiment configurations.
- Training runs.
- Epoch-wise metrics.
- Training statuses.
- AI-generated insights.
- Experiment metadata.

SQLAlchemy provides database interaction and ORM functionality.

---

## 6. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Frontend | React.js | Interactive user interface |
| Build Tool | Vite | Frontend development |
| Styling | Tailwind CSS | Responsive styling |
| UI Components | shadcn/ui / Custom UI | Reusable components |
| Animations | Framer Motion | UI animations |
| Charts | Recharts | Information visualization |
| Backend | Python | Core application logic |
| API Framework | FastAPI | REST API development |
| Deep Learning | PyTorch | Neural network training |
| Validation | Pydantic | Request and response validation |
| ORM | SQLAlchemy | Database operations |
| Database | SQLite | Persistent storage |
| AI Integration | Google Gemini API | AI-powered interpretations |
| HTTP Client | Axios | Frontend API communication |
| State Management | Zustand | Application state |
| Testing | Pytest | Backend testing |
| Version Control | Git | Source code management |

---

## 7. System Architecture

The application follows a modular full-stack architecture.

```text
                 USER
                   |
                   v
          REACT FRONTEND
                   |
          Dashboard / Pages
                   |
          React Components
                   |
          API Service Layer
                   |
                   v
             FASTAPI
                   |
       +-----------+-----------+
       |           |           |
       v           v           v
  Experiment    Training    Gemini AI
  Management    Service     Insights
       |           |
       |           v
       |       Training Worker
       |           |
       |           v
       |       PyTorch Model
       |           |
       |           v
       |     Hidden Layer Hooks
       |           |
       |           v
       |    Mutual Information
       |        Estimator
       |           |
       +-----------+
                   |
                   v
               SQLITE
                   |
                   v
          METRICS & HISTORY
                   |
                   v
           REACT VISUALIZATION
```

### Architecture Workflow

1. The user creates a new experiment from the React dashboard.
2. The frontend sends the experiment configuration to FastAPI.
3. FastAPI validates and saves the configuration.
4. The training service starts a background training task.
5. PyTorch trains the configured neural network.
6. Hidden layer representations are captured during training.
7. The Mutual Information Estimator calculates I(X;T) and I(T;Y).
8. Training metrics are stored in SQLite.
9. The frontend periodically requests updated training information.
10. Recharts visualizes the information-theoretic measurements.
11. The user requests AI interpretation.
12. Gemini analyzes the supplied metric summaries and returns insights.

---

## 8. Project Directory Structure

```text
neural-information-bottleneck-analyzer/
│
├── README.md
├── .gitignore
├── LICENSE
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── config.py
│   │   │
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── dependencies.py
│   │   │   ├── router.py
│   │   │   └── v1/
│   │   │       ├── __init__.py
│   │   │       ├── experiments.py
│   │   │       ├── training.py
│   │   │       ├── metrics.py
│   │   │       └── insights.py
│   │   │
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   ├── ib_estimator.py
│   │   │   ├── network.py
│   │   │   ├── trainer.py
│   │   │   ├── gemini_client.py
│   │   │   └── logger.py
│   │   │
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── experiment.py
│   │   │   ├── training_run.py
│   │   │   ├── metric.py
│   │   │   └── insight.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── experiment.py
│   │   │   ├── training.py
│   │   │   ├── metric.py
│   │   │   └── insight.py
│   │   │
│   │   ├── db/
│   │   │   ├── __init__.py
│   │   │   ├── session.py
│   │   │   ├── base.py
│   │   │   └── init_db.py
│   │   │
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── experiment_service.py
│   │   │   ├── training_service.py
│   │   │   ├── metrics_service.py
│   │   │   └── insight_service.py
│   │   │
│   │   ├── workers/
│   │   │   ├── __init__.py
│   │   │   └── training_worker.py
│   │   │
│   │   └── utils/
│   │       ├── __init__.py
│   │       ├── data_loader.py
│   │       ├── visualization.py
│   │       └── validators.py
│   │
│   ├── tests/
│   ├── data/
│   │   ├── raw/
│   │   ├── processed/
│   │   └── checkpoints/
│   │
│   ├── requirements.txt
│   ├── .env.example
│   └── run.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── main.jsx
│   │   ├── App.jsx
│   │   ├── index.css
│   │   │
│   │   ├── assets/
│   │   ├── components/
│   │   │   ├── layout/
│   │   │   ├── ui/
│   │   │   ├── charts/
│   │   │   ├── experiments/
│   │   │   ├── training/
│   │   │   ├── insights/
│   │   │   └── common/
│   │   │
│   │   ├── pages/
│   │   ├── hooks/
│   │   ├── services/
│   │   ├── store/
│   │   ├── utils/
│   │   └── router/
│   │
│   ├── package.json
│   ├── vite.config.js
│   ├── tailwind.config.js
│   └── .env.example
│
├── database/
│   ├── schema.sql
│   ├── seed.sql
│   └── ib_analyzer.db
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── API_REFERENCE.md
│   ├── IB_THEORY_NOTES.md
│   ├── SETUP_GUIDE.md
│   ├── PROJECT_REPORT.md
│   └── screenshots/
│
├── scripts/
│   ├── setup_backend.sh
│   ├── setup_frontend.sh
│   ├── run_backend.sh
│   ├── run_frontend.sh
│   ├── train_sample.py
│   └── generate_sample_data.py
│
└── .github/
    └── workflows/
        └── ci.yml
```

---

## 9. Backend Implementation

The backend is developed using FastAPI and Python.

### Core Modules

**1. Neural Network Module (`network.py`)**

Responsible for:

- Defining neural network architectures.
- Creating configurable hidden layers.
- Implementing activation functions.
- Capturing hidden representations.
- Supporting CPU-based execution.

**2. Mutual Information Estimator (`ib_estimator.py`)**

Responsible for:

- Estimating I(X;T).
- Estimating I(T;Y).
- Supporting binning-based estimation.
- Providing an extensible MINE implementation.
- Processing intermediate neural representations.

**3. Training Engine (`trainer.py`)**

Responsible for:

- Training neural networks.
- Performing forward and backward propagation.
- Tracking training loss.
- Calculating accuracy.
- Capturing hidden layer activations.
- Recording mutual information metrics.

**4. Training Worker (`training_worker.py`)**

Responsible for:

- Executing training in the background.
- Updating training status.
- Saving epoch-wise metrics.
- Managing experiment execution.

**5. Gemini Client (`gemini_client.py`)**

Responsible for:

- Connecting to the Gemini API.
- Preparing structured metric summaries.
- Sending analytical prompts.
- Processing AI-generated interpretations.

---

## 10. Frontend Implementation

The frontend is developed using React and Vite.

### Main Application Pages

| Page | Description |
|---|---|
| Dashboard | Overall experiment statistics and recent activity |
| Experiments | View and manage experiments |
| Create Experiment | Configure neural network training |
| Experiment Details | Explore training metrics |
| Training Monitor | Monitor active training |
| Compare Experiments | Compare multiple experiment results |
| AI Insights | Explore Gemini-generated interpretations |
| Settings | Manage application preferences |

### Important Components

**InformationPlaneChart.jsx**

The primary visualization component.

Displays the relationship between I(X;T) and I(T;Y) throughout training.

**MutualInfoLineChart.jsx**

Displays mutual information values across training epochs.

**TrainingProgress.jsx**

Displays current training progress and epoch information.

**AIInsightPanel.jsx**

Displays Gemini-generated interpretations.

**ExperimentForm.jsx**

Allows users to configure and create new experiments.

---

## 11. Database Design

SQLite is used for persistent storage.

The database contains four primary entities.

### 11.1 Experiments

Stores experiment configurations.

Suggested fields:

- id
- name
- description
- dataset
- network_configuration
- learning_rate
- batch_size
- total_epochs
- created_at

### 11.2 Training Runs

Stores individual execution records.

Suggested fields:

- id
- experiment_id
- status
- start_time
- end_time
- final_accuracy
- final_loss

### 11.3 Metrics

Stores epoch-wise training measurements.

Suggested fields:

- id
- training_run_id
- epoch
- training_loss
- accuracy
- input_representation_mi
- representation_target_mi
- created_at

### 11.4 AI Insights

Stores AI-generated interpretations.

Suggested fields:

- id
- training_run_id
- insight_type
- prompt_summary
- response
- created_at

The relationships between these entities allow the application to maintain historical experiment data and compare different training runs.

---

## 12. REST API Design

FastAPI exposes REST endpoints for frontend-backend communication.

The following routes describe the proposed API contract.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health information |
| GET | `/api/v1/experiments` | Retrieve experiments |
| POST | `/api/v1/experiments` | Create experiment |
| GET | `/api/v1/experiments/{id}` | Get experiment details |
| PUT | `/api/v1/experiments/{id}` | Update experiment |
| DELETE | `/api/v1/experiments/{id}` | Delete experiment |
| POST | `/api/v1/training/start/{id}` | Start training |
| GET | `/api/v1/training/status/{id}` | Get training status |
| GET | `/api/v1/metrics/{id}` | Retrieve training metrics |
| POST | `/api/v1/insights/{id}` | Generate AI insights |
| GET | `/api/v1/insights/{id}` | Retrieve AI insights |

Interactive API documentation is available through FastAPI's Swagger interface.

```text
http://localhost:8000/docs
```

---

## 13. Gemini AI Integration

Google Gemini provides AI-assisted interpretation of neural network training behavior.

### Workflow

1. User selects a completed or active experiment.
2. The backend retrieves relevant training metrics.
3. Metrics are summarized into a structured prompt.
4. The prompt is sent to Gemini.
5. Gemini analyzes the observed trends.
6. The response is stored in SQLite.
7. The frontend displays the generated interpretation.

### Example Analytical Prompt

```text
You are an AI research assistant specializing
in deep learning and information theory.

Analyze the following neural network training metrics.

Training Epoch: 50
I(X;T): 2.45
I(T;Y): 1.72
Training Loss: 0.18
Training Accuracy: 94.2%

Explain:

1. What the mutual information values indicate.
2. Whether the representation appears to be
   retaining input information.
3. Whether the representation captures
   information relevant to the target.
4. What changes occurred during training.
5. Potential areas for further investigation.

Do not assume compression has occurred unless
the observed measurements support that conclusion.

Provide a clear technical explanation.
```

AI interpretations are generated from available measurements and should not be treated as mathematical proof of a particular learning mechanism.

---

## 14. Installation and Setup

### Prerequisites

Install the following software:

- Python 3.11+
- Node.js 22+
- npm
- Git
- Google Gemini API key

No dedicated GPU is required.

SQLite is used as the default database, so a separate database server is not necessary.

### Step 1: Clone the Repository

```bash
git clone https://github.com/vishakha2121/info-bottleneck-explorer.git

cd info-bottleneck-explorer
```

### Step 2: Backend Setup

Navigate to the backend directory.

```bash
cd backend
```

Create a Python virtual environment.

```bash
python -m venv venv
```

Activate the environment on Windows PowerShell.

```powershell
.\venv\Scripts\Activate.ps1
```

Alternatively, use Windows CMD.

```cmd
venv\Scripts\activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables

Create a `.env` file inside the backend directory.

```env
APP_NAME=Neural Information Bottleneck Analyzer

DEBUG=True

DATABASE_URL=sqlite:///./ib_analyzer.db

GEMINI_API_KEY=your_gemini_api_key

GEMINI_MODEL=your_supported_gemini_model

API_HOST=127.0.0.1

API_PORT=8000
```

Replace the Gemini API key and model configuration with your actual values.

Never commit your `.env` file or expose API credentials publicly.

### Step 4: Start Backend Server

```bash
python run.py
```

Alternatively:

```bash
uvicorn app.main:app --reload
```

Backend URL:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

### Step 5: Frontend Setup

Open another terminal.

Navigate to the frontend directory.

```bash
cd frontend
```

Install dependencies.

```bash
npm install
```

Create a `.env` file.

```env
VITE_API_URL=http://localhost:8000/api/v1
```

Start the development server.

```bash
npm run dev
```

Frontend URL:

```text
http://localhost:5173
```

### Step 6: Run the Application

Open the frontend in your browser:

```text
http://localhost:5173
```

Ensure that both frontend and backend servers are running.

---

## 15. Application Workflow

The typical user workflow is:

**Step 1: Create an Experiment**

Configure the dataset, neural network architecture, learning rate, batch size, and training epochs.

**Step 2: Start Training**

The backend initializes the PyTorch model and begins training.

**Step 3: Capture Representations**

Hidden layer activations are captured during forward propagation.

**Step 4: Estimate Mutual Information**

The application calculates I(X;T) and I(T;Y) using the configured estimation method.

**Step 5: Store Metrics**

Metrics and experiment information are saved in SQLite.

**Step 6: Visualize Results**

The React dashboard displays training curves and the Information Plane.

**Step 7: Generate AI Insights**

Gemini analyzes the available measurements and provides an interpretation.

**Step 8: Compare Experiments**

Users can compare different configurations and investigate how architectural or training changes influence learned representations.

---

## 16. Visualization and Dashboard Design

The application follows a modern research-dashboard design.

### Design Principles

- Dark-mode-first interface.
- Responsive dashboard layout.
- Glassmorphism-inspired cards.
- Interactive data visualizations.
- Smooth transitions.
- Clear metric hierarchy.
- Consistent typography.
- Minimal and professional interface.

### Color Palette

| Element | Color |
|---|---|
| Background | `#0a0a0f` |
| Card Background | `#14141f` |
| Primary Accent | `#8b5cf6` |
| Secondary Accent | `#06b6d4` |
| Success | `#10b981` |
| Warning | `#f59e0b` |
| Danger | `#ef4444` |

### Primary Visualizations

1. Information Plane Scatter Plot.
2. Mutual Information over Epochs.
3. Training Loss Curve.
4. Accuracy Curve.
5. Experiment Comparison Charts.

---

## 17. CPU Optimization

This project is designed to work on systems without dedicated GPU hardware.

Recommended configurations:

- Small neural network architectures.
- Two or three hidden layers.
- Approximately 100–500 neurons per layer, depending on the dataset.
- Small dataset subsets.
- Moderate batch sizes.
- Periodic mutual information calculations rather than unnecessary calculations on every batch.
- Efficient metric storage.

For initial experiments, use synthetic Gaussian datasets or a small MNIST subset.

The MINE estimator can be computationally demanding, so binning-based estimation is a practical starting point.

---

## 18. Testing Strategy

Testing is important for ensuring the reliability of the platform.

### Backend Testing

Use Pytest to test:

- Experiment creation and retrieval.
- Database operations.
- Neural network initialization.
- Training execution.
- Mutual information calculations.
- Metric persistence.
- Gemini client behavior.
- API response validation.

### Frontend Testing

Test:

- Dashboard rendering.
- Experiment creation.
- Form validation.
- API integration.
- Training progress updates.
- Chart rendering.
- AI insight display.
- Error and loading states.

### Integration Testing

Validate the complete workflow:

```text
Create Experiment
       |
       v
Start Training
       |
       v
Calculate Mutual Information
       |
       v
Save Metrics
       |
       v
Display Information Plane
       |
       v
Generate Gemini Insights
       |
       v
Review Experiment
```

---

## 19. Future Enhancements

Potential improvements include:

- Support for additional neural network architectures.
- Convolutional neural network experiments.
- Transformer representation analysis.
- Layer-wise mutual information visualization.
- Advanced mutual information estimators.
- Comparison of different estimators.
- Representation clustering visualization.
- Exportable experiment reports.
- Downloadable CSV metrics.
- Model checkpoint management.
- Additional datasets.
- Advanced experiment reproducibility.
- More comprehensive statistical analysis.
- Research-oriented experiment benchmarking.

---

## 20. Research Significance

The project provides an interactive environment for investigating internal neural network behavior beyond conventional performance metrics.

It connects practical deep learning experimentation with information-theoretic concepts.

Its primary research value is the ability to observe how hidden representations change throughout training and examine the relationship between retained input information and predictive information.

The platform can be used as:

- A deep learning research tool.
- An educational information theory platform.
- A neural representation analysis environment.
- An experimental machine learning dashboard.
- A foundation for advanced research into information-theoretic learning.

---

## 21. Limitations and Considerations

The following considerations are important when interpreting results:

1. Mutual information estimation is challenging for continuous and high-dimensional variables.
2. Binning-based estimation depends on discretization choices.
3. MINE estimates can exhibit variance and optimization sensitivity.
4. Information Plane patterns are not guaranteed to follow one universal training trajectory.
5. Results depend on the dataset, architecture, estimator, and training configuration.
6. CPU-based experiments may take longer for larger datasets.
7. Gemini-generated interpretations may contain inaccuracies and require verification.
8. A low estimated I(X;T) does not automatically prove that a representation is better or that meaningful compression has occurred.

The platform is intended for experimentation and analysis rather than providing definitive theoretical guarantees.

---

## 22. Project Development Roadmap

| Phase | Development Activity | Status |
|---|---|---|
| Phase 1 | Backend architecture | Planned |
| Phase 2 | Neural network implementation | Planned |
| Phase 3 | Mutual information estimation | Planned |
| Phase 4 | Training engine | Planned |
| Phase 5 | REST API development | Planned |
| Phase 6 | SQLite integration | Planned |
| Phase 7 | React dashboard | Planned |
| Phase 8 | Information Plane visualization | Planned |
| Phase 9 | Gemini API integration | Planned |
| Phase 10 | Testing and documentation | Planned |

Update the status as implementation progresses.

---

## 23. Security and Configuration

- Store API credentials in environment variables.
- Exclude `.env` files from Git.
- Validate incoming API requests.
- Avoid exposing internal error details.
- Restrict uploaded dataset sizes.
- Validate experiment configurations.
- Handle external API failures gracefully.
- Avoid logging sensitive API credentials.

---

## 24. Contributing

Contributions and improvements are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Add relevant tests.
5. Commit your changes.
6. Submit a pull request.

Example:

```bash
git checkout -b feature/new-mi-estimator

git add .

git commit -m "Add new mutual information estimator"

git push origin feature/new-mi-estimator
```

---

## 25. License

This project is distributed under the MIT License.

See the `LICENSE` file for additional information.

---

## 26. Author

**Vishakha Katmore**

AI/ML Engineer | Generative AI | Deep Learning | Machine Learning | Python | Full-Stack Development

GitHub: [@vishakha2121](https://github.com/vishakha2121)

Project Repository: [Info Bottleneck Explorer](https://github.com/vishakha2121/info-bottleneck-explorer)

---

## 27. Acknowledgments

This project is inspired by research in:

- Information Bottleneck Theory.
- Deep Learning.
- Mutual Information Estimation.
- Neural Representation Learning.
- Information-Theoretic Machine Learning.

Special acknowledgment to the researchers whose work established the theoretical foundations of information compression and representation learning in neural networks.

---

<p align="center">

  **Neural Information Bottleneck Analyzer**

  *Explore what neural networks learn, what information they retain, and how their internal representations evolve.*

  **Beyond Accuracy. Inside Representation Learning.**

</p>