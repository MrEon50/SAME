# SAME: Self‑Aware Meta‑Evolving Architecture

## 💡 Project Idea (Abstract)
**SAME** is an experimental AI architecture whose goal is to shift the paradigm from classic “learning on weights” to **learning how to learn**.

In traditional models, weights simply encode specific solutions to tasks. In SAME, weights are used to build a **cognitive apparatus** that analyzes the nature of a problem and dynamically generates the optimal strategy for solving it. Instead of memorizing answers, the system learns to recognize the *character* of information and to select the appropriate mental tools for it. This is a foundation for developing AGI (Artificial General Intelligence) capable of smoothly transferring knowledge between vastly different domains.

---

## 🏗️ System Architecture

The project consists of five key layers that cooperate in a closed evolutionary loop:

### 1. Perception Layer
* **SignatureExtractor** – extracts an abstract “fingerprint” from any input signal, regardless of format or size.  
* **DualityCore** – maps the signal onto **8 duality axes** (e.g. Simple‑Complex, Static‑Dynamic, Creative‑Conservative). This allows the model to “sense” the nature of the task before it begins working.

### 2. Memory Layer
* **PatternMemory** – stores successful strategies from the past.  
* **Strategic Forgetting** – an intelligent forgetting mechanism. The system removes strategies that are outdated, rarely used, or ineffective, keeping the knowledge base clean and fresh.

### 3. Strategy Layer
* **StrategyGenerator** – the “meta‑learning brain”. Based on the duality profile and similar patterns from memory, it generates a `LearningStrategy` – a set of parameters (LR, gradient masks, exploration) that steer the thinking process.

### 4. Execution Layer
* **TaskLearner** – a universal learning module that has no fixed “personality”. That personality is imposed on it by the strategy layer depending on the task’s needs.

### 5. Coordination Layer
* **SystemCoordinator** – monitors system health and manages the pace of meta‑evolution, preventing stagnation and ensuring the stable development of cognitive foundations.

---

## 🚀 Getting Started

### Requirements
* Python 3.10+  
* PyTorch

### Running the demo
To see the SAME architecture in action (duality perception, strategy generation, and reward evolution), run:

```bash
python run_same_demo.py
```

### Tests
The system includes a complete suite of tests that verify the correctness of each module:

```bash
python -m unittest discover tests
```

---

## 🎯 AGI Goals
The SAME architecture is designed with the following objectives:
* **Cross‑Domain Transfer** – the ability to apply strategies learned in one domain to entirely different problems.  
* **Self‑Improvement** – continuous analysis of one’s own errors and successes to refine the meta‑cognitive apparatus.  
* **Resistance to Stagnation** – by using duality axes, the system avoids binary logical traps, viewing the world as a spectrum of possibilities.

---

*Project built as a foundation for the further development of autonomous cognitive systems.*