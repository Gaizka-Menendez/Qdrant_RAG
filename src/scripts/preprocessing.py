from pypdf import PdfReader, PdfWriter
from pypdf.generic import Destination
from typing import Dict, List, Any, cast
import unicodedata
import os

reader= PdfReader("./data/Alzheimers Disease From Molecular Mechanisms to Promising.pdf")
bookmarks = reader.outline
# print(bookmarks)

def normalize_title(t: str) -> str:
    # Normaliza acentos y caracteres Unicode
    t = unicodedata.normalize("NFKD", t)
    t = t.lower()
    t = t.replace('\xa0', ' ')
    t = " ".join(t.split())
    return t.strip()

relevant_chunks = {
    "Introduction", 
    "Mechanisms of AD Development",
    "Cholinergic Hypothesis",
    "Targeted Therapeutic Agents for AD", 
    "Small Molecules",
    "Radiopharmaceuticals for the Treatment and Diagnosis of AD", 
    "Radiopharmaceuticals for A Imaging", 
    "Conclusions",
    "References"
}

# Cogemos todas las secciones del pdf

bookmarks_info: List[Dict[str, Any]] = []

for section in bookmarks:
    if isinstance(section, Destination):
        section_title = section.title
        # print(section_title)
        page_number = reader.get_destination_page_number(section)
        bookmarks_info.append({"title": section_title, "start_page": page_number})
    elif isinstance(section, list):
        # print(section[0])
        parent_bookmark = cast(Destination, section[0])
        section_title = parent_bookmark.title
        # print(section_title)
        page_number = reader.get_destination_page_number(parent_bookmark)
        bookmarks_info.append({"title": section_title, "start_page": page_number})

# print("\nBookmarks detectados:")
# for b in bookmarks_info:
#     print(f"- {b['title']} (pág {b['start_page']})")

# Nos quedamos con las secciones que son relevantes de cara al RAG 
 
bookmarks_info_filtered: list[Dict[str, Any]] = []

normalized_relevant = [normalize_title(r) for r in relevant_chunks]

for section in bookmarks_info:
    title_norm = normalize_title(section["title"])
    if title_norm in normalized_relevant:
        bookmarks_info_filtered.append(section)

bookmarks_info_filtered.sort(key=lambda x: x['start_page'])

# print("\nFiltrados relevantes:")
# for b in bookmarks_info_filtered:
#     print(f"- {b['title']} (pág {b['start_page']})")
        
# 

final_pages_division_info: List[Dict[str, Any]] = []
final_page: int = len(reader.pages)

for item, next_item in zip(bookmarks_info_filtered, bookmarks_info_filtered[1:] + [None]):
    start_page = item['start_page']
    if next_item:
        end_page = next_item['start_page'] - 1
    else:
        end_page = final_page - 1
        final_pages_division_info.append({**item, "final_page": end_page})
            

os.makedirs('./data/optimized_chunks', exist_ok=True)

for section in final_pages_division_info:
    writer = PdfWriter()
    name = section['title']
    start_page = section['start_page']
    end_page = section['final_page']
    
    for page_num in range(start_page, end_page + 1): 
        writer.add_page(reader.pages[page_num])

    output_filename = f"{name}.pdf"
    output_path = os.path.join('./data/optimized_chunks', output_filename)
    
    with open(output_path, 'wb') as output_file:
        writer.write(output_file)