import numpy as np
import requests
import tkinter as tk
import re
import nltk

from goose3 import Goose
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import PorterStemmer

nltk.download('punkt', quiet=True)

stemmer = PorterStemmer()

# URLs para extrair o conteúdo
urls = [
    "https://en.wikipedia.org/wiki/The_Stormlight_Archive",
    "https://coppermind.net/wiki/Stormlight_Archive",
    "https://coppermind.net/wiki/Roshar",
]


# quebra do texto em sentenças, removendo partes irrelevantes
def dividir_sentencas(texto):
    texto = re.sub(r'\[.*?\]', '', texto)
    frases = re.split(r'\.\s+', texto)

    resultado = []
    for f in frases:
        f = f.strip()

        if len(f) < 30:
            continue

        # remove lixo comum da wiki
        if any(x in f.lower() for x in [
            "list of", "database", "campaign",
            "isbn", "website", "retrieved",
            "http", "www"
        ]):
            continue

        resultado.append(f)

    return resultado


# tenta extrair o texto usando Goose, e se falhar, usa BeautifulSoup como fallback
def pegar_texto_url(url):

    try:
        g = Goose({'browser_user_agent': 'Mozilla/5.0'})
        artigo = g.extract(url)
        texto = artigo.cleaned_text

        if texto and len(texto) > 200:
            return dividir_sentencas(texto)
    except:
        pass

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers)

        if response.status_code != 200:
            return []

        soup = BeautifulSoup(response.text, "html.parser")
        paragrafos = soup.find_all("p")

        texto = " ".join([p.get_text() for p in paragrafos])

        return dividir_sentencas(texto)
    except:
        return []


print("Carregando base...")

sentencas_originais = []

for url in urls:
    sentencas_originais.extend(pegar_texto_url(url))

print(f"TOTAL: {len(sentencas_originais)} sentenças carregadas!\n")


# pré-processamento básico: lowercase, remoção de pontuação e stemming
def preprocessamento(frase):
    frase = frase.lower()
    frase = re.sub(r'[^\w\s]', '', frase) 

    palavras = nltk.word_tokenize(frase)
    frase_stemmed = " ".join([stemmer.stem(p) for p in palavras])

    return frase_stemmed

print("Processando base...")

sentencas_tratadas = [preprocessamento(s) for s in sentencas_originais]

# TF-IDF com n-grams e remoção de stop words
tfidf = TfidfVectorizer(
    ngram_range=(1,2),
    max_df=0.9,
    min_df=2,
    stop_words='english'
)

matriz = tfidf.fit_transform(sentencas_tratadas)

print("Base pronta!\n")

# função de resposta: calcula similaridade e retorna a sentença mais relevante, com um threshold para evitar respostas ruins
def responder(pergunta, threshold=0.25):

    pergunta_tratada = preprocessamento(pergunta)
    pergunta_vetor = tfidf.transform([pergunta_tratada])

    similaridade = cosine_similarity(pergunta_vetor, matriz)
    scores = similaridade.flatten()

    indice = scores.argmax()

    if scores[indice] < threshold:
        return "I couldn't find a good answer for that. Try asking something else about Roshar or the Stormlight Archive."

    resposta = sentencas_originais[indice]

    # adiciona contexto só se for MUITO relevante
    if scores[indice] > 0.3:
        partes = []

        if indice > 0:
            partes.append(sentencas_originais[indice - 1])

        partes.append(sentencas_originais[indice])

        if indice < len(sentencas_originais) - 1:
            partes.append(sentencas_originais[indice + 1])

        resposta = ". ".join(partes)

        return resposta

# interface gráfica simples com Tkinter
def enviar():
    pergunta = entrada.get()
    if not pergunta.strip():
        return

    chat.config(state='normal')
    chat.insert(tk.END, "You: " + pergunta + "\n")

    resposta = responder(pergunta)

    chat.insert(tk.END, "Bot: " + resposta + "\n\n")
    chat.config(state='disabled')
    chat.see(tk.END)

    entrada.delete(0, tk.END)

def sair():
    janela.destroy()

janela = tk.Tk()
janela.title("Oracle of Roshar")
janela.geometry("600x500")

chat = tk.Text(janela, wrap=tk.WORD, state='disabled', font=("Arial", 10))
chat.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

# mensagem inicial
chat.config(state='normal')
chat.insert(tk.END, "Bot: Greetings, traveler. Welcome to the Oracle of Roshar. What knowledge do you seek?\n\n")
chat.config(state='disabled')

entrada = tk.Entry(janela, font=("Arial", 11))
entrada.pack(padx=10, pady=5, fill=tk.X)
entrada.bind("<Return>", lambda event: enviar())

botao = tk.Button(janela, text="Send", command=enviar, bg="#2c3e50", fg="white")
botao.pack(pady=5)

botao_sair = tk.Button(janela, text="Exit", command=sair, bg="#c0392b", fg="white")
botao_sair.pack(pady=5)

janela.mainloop()