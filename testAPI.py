import dashscope
input_texts = "These clothes are well made and look great. They were worth the wait. I'd shop here again."

resp = dashscope.TextEmbedding.call(
model="text-embedding-v4",
input=input_texts,
dimension=1024,
)
print(resp)