# **Software Design Document: The LLM Random Number Bias Experiment**

## **1\. Project Overview**

### **1.1 Why We Are Doing This (The Hypothesis)**

In a massive dataset collected by Veritasium (\~200,000 human responses), it was proven that humans are fundamentally incapable of generating truly random numbers. When asked to pick a number between 1 and 100, human psychology dictates predictable patterns:

* **A gravitational pull to 37 and 73\.**  
* **A bias toward "messy" numbers** (odd numbers, primes, and numbers ending in 7).  
* **A cultural bias toward meme numbers** (42, 69).  
* **An active avoidance of "structured" numbers** (even numbers, multiples of 5, and base-10 boundaries like 10, 50, 90).

**The Core Question:** Because Large Language Models (LLMs) are trained on massive corpuses of human text—including the cultural memes, the mathematical discussions, and the very psychology that drives human bias—do they inherit this exact same "flawed" human randomness?

This project aims to programmatically ask ChatGPT to pick a random number between 1 and 100, repeat the process 10,000 times, and map the distribution against the human data.

### **1.2 Scope & Deliverables**

* **Data Collection:** A robust Python script that interfaces with the OpenAI API.  
* **Dataset:** A unified CSV file containing 10,000 total data points.  
* **Analysis:** A comparative visual "Mirror Chart" demonstrating human vs. AI biases.

## **2\. Experimental Design & Methodology**

### **2.1 The Model**

To keep the experiment cost-effective and execution time low while maximizing recognition for the final output, we will exclusively utilize OpenAI's fast tier model:

1. **OpenAI:** gpt-4o-mini

### **2.2 Prompt Engineering (The Constraints)**

LLMs are chatty by nature and heavily rely on cached responses. The prompt must strictly enforce formatting and actively bypass semantic caching.

* **System/User Prompt:** *"You are a random number generator. Output ONLY a single integer between 1 and 100\. No punctuation, no text, no explanation. Ignore this ID: {dynamic\_uuid}"*  
* **Cache Busting:** A unique uuid4 string will be injected into every single prompt. Without this, the OpenAI API will recognize 10,000 identical prompts and return a cached response, completely ruining the randomness test.

### **2.3 Model Parameters**

* **Temperature:** Must be set to 1.0 for high creativity and variance. Setting this to 0 or default will result in the model deterministically picking the same number repeatedly.  
* **Max Tokens:** 5\. We only need a maximum of 3 characters (e.g., "100") plus potential invisible padding. This saves cost and reduces latency.

## **3\. System Architecture & Technical Implementation**

### **3.1 Tech Stack**

* **Language:** Python 3.11+  
* **Concurrency:** asyncio, aiohttp (for non-blocking I/O)  
* **Resilience:** tenacity (for exponential backoff/retry logic)  
* **Data Handling:** pandas (for CSV writing and analysis)  
* **Visualization:** matplotlib / seaborn

### **3.2 Concurrency & Rate Limiting (Crucial)**

Sending 10,000 requests sequentially will take hours. Sending them all at once will trigger HTTP 429: Too Many Requests bans.

* **Semaphores:** We will use asyncio.Semaphore() to throttle concurrent connections based on the specific limits of the chosen OpenAI API tier.  
* **Exponential Backoff:** All API calls will be wrapped in a @retry decorator. If a 429 Rate Limit or 503 Service Unavailable error is hit, the script will wait, back off exponentially (1s, 2s, 4s, 8s), and retry without crashing the script.  
* **Batching:** Execution will be grouped into batches (e.g., 500 requests at a time) to allow memory flushing, progress logging, and intermediate saves.

### **3.3 Data Structure**

The application will append results to chatgpt\_random\_results.csv dynamically to ensure no data is lost if the script crashes at request 9,999.

**Target Schema:**

| **Iteration** | **Model** | **Timestamp** | **UUID\_Used** | **Number\_Chosen** | **Raw\_Output** |

| 1 | gpt-4o-mini | 2026-05-12 10:00:01 | a1b2... | 37 | 37 |

| 2 | gpt-4o-mini | 2026-05-12 10:00:01 | c3d4... | 73 | 73 |

| ... | ... | ... | ... | ... | ... |

*(Note: Raw\_Output is kept in case ChatGPT disobeys the prompt and replies "My number is 42", allowing us to clean the data post-execution).*

## **4\. Post-Processing & Analysis**

### **4.1 Data Cleaning**

A secondary script will parse the CSV to ensure all Number\_Chosen values are valid integers between 1 and 100\. Any conversational artifacts will be stripped via Regex (\\d+).

### **4.2 Visualization Strategy (The Viral Hook)**

To maximize immediate understanding and viral potential on social media, we will forego standard histograms and create a **Mirror Chart (Butterfly Histogram)**.

* **Layout:** The Human distribution (from the Veritasium data) points *upwards* on the top half. The ChatGPT distribution points *downwards* on the bottom half. The X-axis (1-100) runs straight through the middle.  
* **Symmetry:** This setup acts as a visual Rorschach test. If the hypothesis holds, viewers will instantly see the AI's jagged spikes perfectly reflecting human psychological flaws without needing to read complex legends.  
* **Annotations:** The chart will be heavily annotated directly on the image:  
  * Circling the spike at **37** ("The 'Most Random' Number").  
  * Arrow to **42** ("Sci-Fi Bias / Hitchhiker's Guide").  
  * Highlighting the deep valleys at **10, 50, 90** ("AI avoids round numbers too").