import os
from dotenv import load_dotenv
load_dotenv()
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
import glob
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT")    
os.environ["LANGSMITH_TRACING"] = "true"

class RAG:
    def __init__(self, csv_folder: str):
        self.csv_folder = csv_folder
        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None
        self.build_rag()
    
    def load_files(self):
        files = glob.glob(os.path.join(self.csv_folder, "*.csv"))
        dataframes = []
        for f in files:
            try:
                df = pd.read_csv(f)
                df.columns = [col.lower().strip() for col in df.columns]
                if "question" in df.columns and "answer" in df.columns:
                    if "label" not in df.columns:
                        df["label"] = "general"
                    df["source"] = os.path.basename(f)
                    dataframes.append(df[["question", "answer", "label", "source"]])    
            except Exception as e:
                print(f"Error loading {f}: {e}")
        final_dataframe = pd.concat(dataframes, ignore_index=True)
        final_dataframe = final_dataframe.drop_duplicates()
        print(f"Loaded{len(final_dataframe)} rows from all csvs")
        return final_dataframe    
    
    def build_into_documents(self, df):
        documents = []

        for _, row in df.iterrows():
            content = f"""
                Label: {row['label']}
                Question: {row['question']}
                Answer: {row['answer']}
                Source: {row['source']}
            """.strip()

            documents.append(
            Document(
                page_content=content,
                metadata={
                    "label": row["label"],
                    "source": row["source"]
                }
            )
        )
        return documents
    
    def split_documents(self, documents):
        splitter = RecursiveCharacterTextSplitter(chunk_size= 300, chunk_overlap=100)
        return splitter.split_documents(documents)
    
    
    def get_prompt_template(self):
        
        template = """
You are an investment assistant specialized in Warren Buffett.

Use only the provided context.

If the question is broad or general, synthesize information across all relevant retrieved documents into one coherent answer.

Do not require the question to exactly match the wording in the dataset.
Combine relevant facts from multiple retrieved entries when possible.

If the retrieved context is truly insufficient, say:
"The dataset does not contain enough information."

CONTEXT:
{context}

QUESTION:
{input}

FINAL ANSWER:
"""

        return PromptTemplate(
            template=template,
            input_variables=["context", "input"]
        )
    
    def build_rag(self):
        df = self.load_files()
        document = self.build_into_documents(df)
        print(f"Built {len(document)} documents")
        #splitted_documents = self.split_documents(document)
        embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")
        self.vectorstore = FAISS.from_documents(document, embeddings)
        self.retriever = self.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 30}
        )
        llm = ChatOpenAI(model = 'gpt-4o-mini', temperature=0)
        prompt_template = self.get_prompt_template()
        qa_chain = create_stuff_documents_chain(llm, prompt_template)
        
        self.qa_chain = create_retrieval_chain(self.retriever, qa_chain)
        
    def answer_question(self, question: str):
        result = self.qa_chain.invoke({"input": question})
        return {
            "question": question,
            "answer": result["answer"],
            "sources": [doc.metadata["label"] for doc in result["context"]]
        }        
        
        
            
    



