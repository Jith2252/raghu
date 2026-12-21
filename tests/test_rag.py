from src import rag_assistant as rag


def test_empty_knowledge_base_is_reported(tmp_path):
    kb = rag.KnowledgeBase(tmp_path)
    assert kb.is_empty
    assert rag.answer(kb, "What is the exam policy?")["mode"] == "empty"


def test_readme_is_ignored(tmp_path):
    (tmp_path / "README.md").write_text("ignore me")
    assert rag.KnowledgeBase(tmp_path).is_empty


def test_chunking_overlaps_and_covers_text():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = rag.chunk_text(text, size=100, overlap=20)
    assert len(chunks) >= 3 and chunks[0].startswith("w0") and "w299" in chunks[-1]


def test_retrieval_returns_relevant_source_and_sources(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (tmp_path / "exams.txt").write_text("Students must bring photo identification to every examination hall.")
    (tmp_path / "library.txt").write_text("The library opens at nine and offers quiet study rooms.")
    res = rag.answer(rag.KnowledgeBase(tmp_path), "What identification is needed for the examination?")
    assert res["mode"] == "extractive" and res["sources"][0]["source"] == "exams.txt"


def test_unrelated_question_is_not_answered(tmp_path):
    (tmp_path / "exams.txt").write_text("Students must bring photo identification to the examination.")
    assert rag.answer(rag.KnowledgeBase(tmp_path), "quantum chromodynamics lagrangian")["mode"] == "not_found"


def test_partial_keyword_match_is_not_an_answer(tmp_path):
    (tmp_path / "exams.txt").write_text("Students must bring photo identification to the examination exam hall.")
    res = rag.answer(rag.KnowledgeBase(tmp_path), "What is the exam retake fee?")
    assert res["mode"] == "not_found"


def test_sample_documents_are_flagged(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (tmp_path / "SAMPLE_rules.md").write_text("Minimum attendance required for examination eligibility is 75 percent.")
    res = rag.answer(rag.KnowledgeBase(tmp_path), "What attendance is required for examination eligibility?")
    assert "SAMPLE" in res["answer"]
