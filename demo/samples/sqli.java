import java.sql.*;

public class SqlExample {
    void bad(Connection conn, String userInput) throws SQLException {
        Statement stmt = conn.createStatement();
        ResultSet rs = stmt.executeQuery("SELECT * FROM users WHERE name = '" + userInput + "'");
        rs.next();
    }
}
