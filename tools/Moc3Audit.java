import java.nio.file.*;
import java.util.*;
import org.umamo.format.moc3.moc.*;
import org.umamo.format.moc3.decode.MocDecoder;
import org.umamo.format.moc3.model.*;

public class Moc3Audit {
    private static String esc(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("Usage: Moc3Audit <path.moc3>");
            System.exit(1);
        }
        byte[] bytes = Files.readAllBytes(Path.of(args[0]));
        var doc = MocDecoder.INSTANCE.decode(MocCodec.INSTANCE.read(bytes));
        var params = doc.getParameters();
        var meshes = doc.getArtMeshes();

        Map<String, List<String>> nonZeroBsByMesh = new LinkedHashMap<>();
        Map<String, Integer> bsCountByParam = new LinkedHashMap<>();
        for (BlendShape bs : doc.getBlendShapes()) {
            String pid = params.get(bs.getParameterIndex()).getId();
            bsCountByParam.merge(pid, 1, Integer::sum);
            if (!"ArtMesh".equals(bs.getTarget().toString()) && !bs.getTarget().toString().contains("ART_MESH")) {
                continue;
            }
            int tidx = bs.getTargetIndex();
            if (tidx < 0 || tidx >= meshes.size()) continue;
            String mid = meshes.get(tidx).getId();
            float maxAbs = 0f;
            for (var kf : bs.getKeyforms()) {
                if (kf instanceof BlendShapeKeyform.Mesh mkf) {
                    for (float v : mkf.getForm().getVertexPositions()) {
                        float a = Math.abs(v);
                        if (a > maxAbs) maxAbs = a;
                    }
                }
            }
            if (maxAbs > 1e-4f) {
                nonZeroBsByMesh.computeIfAbsent(mid, k -> new ArrayList<>()).add(pid);
            }
        }

        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"parameter_count\": ").append(params.size()).append(",\n");
        sb.append("  \"art_mesh_count\": ").append(meshes.size()).append(",\n");
        sb.append("  \"blend_shape_count\": ").append(doc.getBlendShapes().size()).append(",\n");

        sb.append("  \"art_meshes\": [");
        for (int i = 0; i < meshes.size(); i++) {
            if (i > 0) sb.append(", ");
            sb.append(esc(meshes.get(i).getId()));
        }
        sb.append("],\n");

        sb.append("  \"blend_shape_counts_by_param\": {");
        int pi = 0;
        for (var e : bsCountByParam.entrySet()) {
            if (pi++ > 0) sb.append(", ");
            sb.append(esc(e.getKey())).append(": ").append(e.getValue());
        }
        sb.append("},\n");

        sb.append("  \"nonzero_blend_shapes_by_mesh\": {");
        int mi = 0;
        for (var e : nonZeroBsByMesh.entrySet()) {
            if (mi++ > 0) sb.append(", ");
            sb.append(esc(e.getKey())).append(": [");
            var lst = e.getValue();
            for (int j = 0; j < lst.size(); j++) {
                if (j > 0) sb.append(", ");
                sb.append(esc(lst.get(j)));
            }
            sb.append("]");
        }
        sb.append("}\n");
        sb.append("}\n");
        System.out.print(sb.toString());
    }
}
