# 📄 Projet RAG – Description et Mise en œuvre

Instructions : 



\- activer l'environnement virtuel utilisé et installer les outils nécessaires.

\- executer cette commande pour démarrer l'interface : streamlit run app.py

\- à partir de l'interface, on peut :

&#x09;-importer des fichiers pour les embedder, ce qui peut prendre quelques minutes selon la taille du fichier

&#x09;-poser des questions au chatbot 

&#x09;-supprimer les embeddings d'un fichier en spécifiant son nom.



## 1\) Outils et installation



Ce projet implémente un système de Retrieval-Augmented Generation (RAG) en utilisant un modèle de langage local via Ollama.



\-Création de l’environnement virtuel pour l'installation des bibliothèque:



python -m venv venv

source venv/bin/activate 



\-Outils utilisés :



Language Python : sudo apt install python3-pip : pip pour installer les librairies.



Ollama (LLM local) :curl -fsSL https://ollama.com/install.sh | sh



Docling (extraction de texte) : pip install docling 



FAISS (base vectorielle) : pip install faiss-cpu, malgré les limitations de faiss on l'a utilisé puisqu'elle permet un usage localement facile, simple et fiable pour les petits datasets, mais pour une version plus évoluée client serveur, une base vectorielle comme Qdrant serait plus adaptée et favorable pour un déploiement à plus grande échelle. 



LangChain Text Splitters (chunking) : pip install -U langchain-text-splitters 



NumPy : pip install NumPy



Streamlit (interface) : pip install streamlit



Téléchargement des modèles :



ollama pull llama3.2 : modèle choisi

ollama pull nomic-embed-text : modèle utilisé pour créer les embedding.



## 2\) Organisation du projet



data/ : contient les documents (PDF, Word, texte)



ingest.py : ingestion et indexation



query.py : interrogation du système RAG



app.py : interface utilisateur avec Streamlit



vectorstore/ : index FAISS et métadonnées.



## 3\) Extraction du texte (Docling)



Les documents sont convertis en texte à l’aide de Docling : PDF, Word et texte brut sont supportés nativement, les fichiers Excel sont partiellement supportés, mais nécessitent un traitement spécifique car ils contiennent des données tabulaires, pour s'assurer que l'extraction des données est faite correctement.

La fonction export\_to\_text() permet d’obtenir le contenu textuel exploitable.

On vérifie premièrement si le fichier est déjà indexé, si non commence l'extraction de texte ainsi de suite, et si le fichier n'existe pas dans le dossier data il sera copié dedans.

Une barre de progression a été ajoutée pour informer l’utilisateur pendant l’ingestion des documents.



## 4\) Chunking (Segmentation du texte)



Le texte extrait est découpé en segments appelés chunks à l’aide de RecursiveCharacterTextSplitter.



Stratégie utilisée :

Taille du chunk : 300 caractères 

Chevauchement : 50 caractères



Cette stratégie permet de :

préserver le contexte

éviter la perte d’information entre deux segments



## 5\) Embedding et stockage vectoriel



Chaque chunk est transformé en vecteur numérique à l’aide du modèle : nomic-embed-text, on vérifie avant si le fichier voulu est déjà indexé en vérifiant son nom.



Les embeddings sont stockés dans une base vectorielle FAISS, permettant une recherche sémantique rapide et efficace.



Les métadonnées associées incluent :



le texte du chunk

la source du document : pour permettre de vérifier les informations dans les documents fournis.



Il existe aussi la possibilité de supprimer un fichier et ses embeddings ce qui n'est pas nativement dans faiss mais on l'implémente en supprimant tout et restocké les embeddings des autres fichiers ce qui pourra être couteux dans le cas des datasets larges.



## 6\) Interrogation du système (Query)



Lorsqu’un utilisateur pose une question :La question est transformée en embedding, FAISS recherche les chunks les plus similaires, les chunks récupérés sont fournis comme contexte au modèle de langage, le modèle génère une réponse basée uniquement sur ce contexte.

Un seuil de similarité est appliqué afin de filtrer les résultats non pertinents, même s’ils font partie des k plus proches voisins.

Le modèle utilisé pour les embedding est multilingue ce qui permettra de répondre dans a même language de la question mais pour éviter les erreurs de traduction surtout pour un context spécialisé et technique le modèle est contraint à répondre dans la même langue du context.



## 7\) Limitations connues



\-Le streaming des réponses n’est pas supporté par le modèle llama3.2

\-Temps de traitement des fichiers volumineux: on pourra augmenter la taille des chunks, utiliser le multiprocessing ou utiliser le gpu ...

\-Absence des numéros de page dans les sources : puisque cette méthode : result.document.export\_to\_text() fournit un texte linéaire reconstruit à partir du document, mais ne conserve pas la structure physique du PDF donc on est limité à donner que le nom du fichier dans la partie sources.

\-Une amélioration possible serait d’implémenter un mécanisme d’annulation de l’ingestion en cours



## 8\) Conclusion



Ce projet démontre une implémentation fonctionnelle et modulaire d’un système RAG local, combinant extraction de documents, recherche sémantique et génération de réponses contextualisées.



