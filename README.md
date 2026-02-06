# DistilBERT Sentiment Classification with LoRA

## Overview
 This project demonstrates fine-tuning DistilBERT for binary sentiment classification (Positive / Negative) using LoRA (Low-Rank Adaptation). The goal was to adapt a large language model efficiently, using minimal trainable parameters, while still achieving solid performance.

 The project was built as a learning-focused experiment around modern NLP fine-tuning workflows using Hugging Face Transformers, PEFT, and PyTorch.

### Model and Approach

*  **Base model:** distilbert-base-uncased

* **Task:** Sequence classification (sentiment analysis)

* **Fine-tuning method:** LoRA (parameter-efficient fine-tuning)

* **Trainable parameters:** ~739K

* **Total parameters:** ~67.7M

* **Trainable percentage:** ~1.09%

Instead of updating the full model, LoRA adapters were injected into the attention layers, which significantly reduced training cost and memory usage.

### Dataset

* Small labeled text dataset for sentiment classification

* Split into training and evaluation sets

* Tokenized using the DistilBERT tokenizer

### Training Configuration

* Epochs: 1

* Batch size: 16

* Learning rate: 2e-4

* Optimizer: AdamW (via Trainer)

* Evaluation: After training epoch

* Hardware: Apple Silicon (MPS backend)

Results

After a single epoch of training:

Metric	  |    Value
Accuracy	    79.6%
F1 Score	    0.80
Validation Loss	0.469
Training Time	~25 seconds

Example predictions:
 "This movie was fantastic, I loved it" -> Positive
 "The plot was confusing and the acting was mediocre" -> Negative

### Challenges Encountered
1. Hugging Face API Changes

 Some Trainer arguments such as evaluation_strategy, tokenizer, and logging_dir caused runtime errors due to version changes.

 Solution:

 Updated arguments to match the installed Transformers version

 Removed deprecated parameters

 Used environment variables for TensorBoard logging

2. Long Training Time Concerns

 Initial training appeared slow due to first-time model loading and adapter initialization.

 Solution:

 Verified that the delay was from setup, not training itself

 Confirmed training speed once steps started executing

3. Missing / Unexpected Weights Warnings

 Warnings appeared when loading the base model for a new downstream task.

 Solution:

 Confirmed this behavior is expected when adding a new classification head

 Ensured training proceeded normally

### What I Learned

* How LoRA dramatically reduces trainable parameters while maintaining performance

* How Hugging Face Trainer and PEFT work together

* How to debug version mismatches and deprecation warnings

* Practical understanding of fine-tuning transformers on consumer hardware

* This project strengthened my understanding of modern NLP workflows and parameter-efficient fine-tuning techniques.

### Conclusion

 This project shows that efficient fine-tuning with LoRA can deliver strong results without the cost of full model training. It serves as a solid foundation for scaling to larger datasets or experimenting with other transformer-based models.