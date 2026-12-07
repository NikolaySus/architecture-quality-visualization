import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.ru.RussianAnalyzer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.BoostQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.Sort;
import org.apache.lucene.search.SortField;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.FSDirectory;

/** The Anserini/Pyserini MIRACL first stage, operating on a verified legacy Lucene index. */
public class MiraclPool {
    private static final Sort ORDER = new Sort(
        SortField.FIELD_SCORE, new SortField("id", SortField.Type.STRING_VAL));

    private static record Result(String qid, List<String> raw, float boundary, float following) {}

    private static Result search(String line, RussianAnalyzer analyzer, IndexSearcher searcher)
            throws IOException {
        String[] fields = line.split("\\t", 2);
        Map<String, Long> terms = new HashMap<>();
        try (TokenStream stream = analyzer.tokenStream("contents", fields[1])) {
            CharTermAttribute term = stream.addAttribute(CharTermAttribute.class);
            stream.reset();
            while (stream.incrementToken()) {
                terms.merge(term.toString(), 1L, Long::sum);
            }
            stream.end();
        }
        BooleanQuery.Builder builder = new BooleanQuery.Builder();
        for (var entry : terms.entrySet()) {
            var clause = new TermQuery(new Term("contents", entry.getKey()));
            builder.add(new BoostQuery(clause, entry.getValue().floatValue()), BooleanClause.Occur.SHOULD);
        }
        ScoreDoc[] hits = searcher.search(builder.build(), 1000, ORDER, true).scoreDocs;
        List<String> raw = new ArrayList<>();
        for (int i = 0; i < Math.min(100, hits.length); i++) {
            raw.add(searcher.doc(hits[i].doc).get("raw"));
        }
        return new Result(fields[0], raw, hits.length < 100 ? -1 : hits[99].score,
                           hits.length < 101 ? -1 : hits[100].score);
    }

    private static void writeString(DataOutputStream out, String text) throws IOException {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        out.writeInt(bytes.length);
        out.write(bytes);
    }

    public static void main(String[] args) throws Exception {
        try (FSDirectory dir = FSDirectory.open(Path.of(args[0]));
             DirectoryReader reader = DirectoryReader.open(dir);
             RussianAnalyzer analyzer = new RussianAnalyzer();
             BufferedReader topics = Files.newBufferedReader(Path.of(args[1]), StandardCharsets.UTF_8);
             DataOutputStream out = new DataOutputStream(new BufferedOutputStream(System.out))) {
            if (reader.numDocs() != 9543918) {
                throw new IOException("Wrong MIRACL document collection");
            }
            IndexSearcher searcher = new IndexSearcher(reader);
            searcher.setSimilarity(new BM25Similarity(0.9f, 0.4f));
            ExecutorService pool = Executors.newFixedThreadPool(4);
            try {
                while (true) {
                    List<Future<Result>> pending = new ArrayList<>();
                    for (int i = 0; i < 16; i++) {
                        String line = topics.readLine();
                        if (line == null) break;
                        pending.add(pool.submit(() -> search(line, analyzer, searcher)));
                    }
                    if (pending.isEmpty()) break;
                    for (Future<Result> item : pending) {
                        Result result = item.get();
                        writeString(out, result.qid());
                        out.writeInt(result.raw().size());
                        out.writeFloat(result.boundary());
                        out.writeFloat(result.following());
                        for (String raw : result.raw()) writeString(out, raw);
                    }
                    out.flush();
                }
            } finally {
                pool.shutdownNow();
            }
        }
    }
}
