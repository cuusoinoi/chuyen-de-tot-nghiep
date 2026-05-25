public class XssExample {
    String render(String input) {
        return "<div>" + input + "</div>";
    }
}
