"""Local OpenAI-compatible text completion transport for author continuation prompts."""
from .base import LLMResponse
from .local_vllm import LocalVLLMClient
from tenacity import retry,stop_after_attempt,wait_exponential

class LocalCompletionClient(LocalVLLMClient):
    prompt_mode = 'completion'
    @retry(stop=stop_after_attempt(3),wait=wait_exponential(min=1,max=8))
    def complete(self,prompt,*,system=None,max_tokens=300,temperature=0.0,stop=None):
        if system:
            raise ValueError('Author completion prompts do not use a chat system message')
        r=self._client.completions.create(model=self.model,prompt=prompt,max_tokens=max_tokens,
            temperature=temperature,top_p=1,frequency_penalty=0,presence_penalty=0,stop=stop)
        return LLMResponse(text=r.choices[0].text.strip(),prompt_tokens=getattr(r.usage,'prompt_tokens',0),
            completion_tokens=getattr(r.usage,'completion_tokens',0),raw=r,metadata={'finish_reason':r.choices[0].finish_reason})
