import time
from langchain_openai import ChatOpenAI

BASE_URL = "https://benhima-mohamed-amine--llm-service-serve.modal.run/v1"

llm = ChatOpenAI(
    base_url=BASE_URL,
    api_key="dummy",
    model="openai/gpt-oss-20b",
    streaming=True,
)

print("Testing streaming...\n")
print("Response: ", end="", flush=True)

start_time = time.time()
first_chunk = True

for chunk in llm.stream("Count from 1 to 5"):
    if first_chunk:
        ttfb = time.time() - start_time
        print(f"[TTFB: {ttfb:.3f}s] ", end="", flush=True)
        first_chunk = False
    print(chunk.content, end="", flush=True)
