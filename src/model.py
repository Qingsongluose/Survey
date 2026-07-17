import time
import requests
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

class APIModel:

    def __init__(self, model, api_key, api_url) -> None:
        self.__api_key = api_key
        self.__api_url = api_url
        self.model = model
        
    def __req(self, text, temperature, max_try=5):
        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {self.__api_key}',
            'Content-Type': 'application/json'
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": text}
            ],
            "temperature": temperature
        }

        for attempt in range(max_try):
            try:
                response = requests.post(
                    self.__api_url, 
                    headers=headers, 
                    json=payload, 
                    timeout=120 
                )
                
                if response.status_code == 200:
                    try:
                        res_json = response.json()
                        content = res_json['choices'][0]['message']['content']
                        if content:
                            return content
                        else:
                            print("    [API Warning] Empty response content.")
                            return ""
                    except Exception as e:
                        print(f"    [API Error] Failed to parse JSON response: {e}")
                        return None
                else:
                    if response.status_code == 429:
                        wait_time = 5 + attempt * 5
                        print(f"    [API Warning] 429 Too Many Requests. Waiting {wait_time}s to retry ({attempt+1}/{max_try})...")
                        time.sleep(wait_time)
                        continue
                        
                    print(f"    [API Error] HTTP {response.status_code}: {response.text[:100]}")
                    if response.status_code in [401, 403, 404]:
                        return None
            
            except requests.exceptions.Timeout:
                print(f"    [API Error] Request timed out after 120 seconds ({attempt+1}/{max_try}).")
            except requests.exceptions.ConnectionError:
                print(f"    [API Error] Connection failed ({attempt+1}/{max_try}).")
            except Exception as e:
                print(f"    [API Error] Unexpected error: {e}")
            
            time.sleep(3 + attempt * 2)

        print("    [API Fail] Retry limit reached.")
        return None
    
    def chat(self, text, temperature=1):
        res = self.__req(text, temperature, max_try=5)
        if res is None:
            return ""
        return res

    def batch_chat(self, text_batch, temperature=0):
        results = [""] * len(text_batch)
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_idx = {}
            for i, text in enumerate(text_batch):
                future_to_idx[executor.submit(self.chat, text, temperature)] = i
                time.sleep(1)
                
            for future in tqdm(as_completed(future_to_idx), total=len(text_batch), desc="Batch API Call"):
                idx = future_to_idx[future]
                try:
                    res = future.result()
                    results[idx] = res
                except Exception as e:
                    print(f"    [Batch Error] Failed to process index {idx}: {e}")
                    results[idx] = ""
                    
        return results
