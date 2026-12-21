"""Pure Python metric definitions, importable without ML libraries."""
def one_image(reference,bank,retrieved,k):
    reference=set(reference);available=reference&set(bank);selected=set(retrieved[:k])
    if len(selected)!=k:raise ValueError('Need K distinct retrieved lemmas')
    hits=len(available&selected)
    return dict(hits=hits,reference=len(reference),available=len(available),k=k,
                recall_available=hits/len(available) if available else None)

def summarize(rows):
    h=sum(x['hits'] for x in rows);a=sum(x['available'] for x in rows);r=sum(x['reference'] for x in rows)
    valid=[x['recall_available'] for x in rows if x['recall_available'] is not None]
    return dict(images=len(rows),image_lemma_hits=h,reference_image_lemmas=r,available_image_lemmas=a,
        bank_coverage=a/r if r else None,micro_recall_available=h/a if a else None,
        macro_recall_available=sum(valid)/len(valid) if valid else None,
        micro_recall_all=h/r if r else None,reference_overlap_at_k=h/sum(x['k'] for x in rows),
        images_with_available_reference=len(valid),images_without_available_reference=len(rows)-len(valid))
