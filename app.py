import ollama


#load the dataset

dataset =[]
with open('cat-facts.txt','r', encoding='utf-8') as file:
    dataset = file.readlines()
    print(f'Loaded{len(dataset)} entries')


#implement th eretrival system


EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'



VECTOR_DB =[]

def add_chunk_to_database(chunk):
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
    VECTOR_DB.append((chunk,embedding))

for i, chunk in enumerate(dataset):
    add_chunk_to_database(chunk)
    print(f'Added chunk{i+1}/{len(dataset)} to the database')

def cosine_similarties(a, b):
    dot_product = sum([x * y for x, y in zip(a,b)])
    norm_a = sum([x ** 2 for x in a]) ** 0.5
    norm_b = sum([x ** 2 for x in b]) ** 0.5
    return dot_product / (norm_a * norm_b)

def retrieve(query, top_n=3):
    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]  
    similarties = []
    for chunk, embedding in VECTOR_DB:
        similarty = cosine_similarties(query_embedding, embedding) 
        similarties.append((chunk, similarty))
    
    similarties.sort(key=lambda x: x[1], reverse=True)

    return similarties[:top_n]




    #Chat
while True:
    input_query = input('Ask any question about Cat, to exit type EXIT:')
    if input_query == 'EXIT':
        break

    retrieved_knowledge = retrieve(input_query)

    print('Retrieved knowledge:')

    for chunk, similarty in retrieved_knowledge:
        print(f' - (similarty: {similarty:.2f}){chunk}')

    instruction_prompt = f'''You are a helpful chatbot
    use only the following pieces of context to answer the question. Don't make up any new information:
    {([f' - {chunk}' for chunk, similarty in retrieved_knowledge])}
    '''

    stream = ollama.chat(
        model = LANGUAGE_MODEL,
        messages=[
        {'role': 'system', 'content': instruction_prompt},
        {'role': 'user', 'content': input_query}
        ],
        stream=True,
        )

        
    print('chatbot response:')
    for chunk in stream:
       print(chunk['message']['content'], end ='', flush=True)
