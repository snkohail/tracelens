<?php
if ($_SERVER["REQUEST_METHOD"] == "POST") {
    $room = $_POST["room"];
    $checkin = strtotime($_POST["checkin"]);
    $checkout = strtotime($_POST["checkout"]);
    $budget = $_POST["budget"];
    switch ($room) {
        case "standard": $price = 100; break;
        case "deluxe": $price = 150; break;
        case "suite": $price = 200; break;
    }
    $nights = ($checkout - $checkin) / 86400;
    $total = $nights * $price;
    echo "Total: $" . $total;
    if ($total > $budget) { echo " (over budget)"; }
}
?>
<form method="post">
  <select name="room"><option value="standard">Standard</option><option value="deluxe">Deluxe</option><option value="suite">Suite</option></select>
  <input type="date" name="checkin"><input type="date" name="checkout"><input type="text" name="budget">
  <input type="submit">
</form>
