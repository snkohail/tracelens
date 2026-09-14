<?php
// Hotel booking: validate the form, compute the number of nights and the total cost, compare with the budget.
$rates = ['standard' => 100, 'deluxe' => 150, 'suite' => 200];
$errors = [];

if (empty($_POST['checkin']) || empty($_POST['checkout'])) {
    $errors[] = "Please enter both dates.";
}
if (!isset($_POST['budget']) || !is_numeric($_POST['budget']) || floatval($_POST['budget']) <= 0) {
    $errors[] = "Please enter a positive budget.";
}
$room = isset($_POST['room']) ? htmlspecialchars(trim($_POST['room'])) : '';
if (!array_key_exists($room, $rates)) {
    $errors[] = "Please choose a room type.";
}

if (empty($errors)) {
    $checkin = strtotime($_POST['checkin']);
    $checkout = strtotime($_POST['checkout']);
    $budget = floatval($_POST['budget']);
    $today = strtotime(date('Y-m-d'));
    if ($checkin < $today) {
        $errors[] = "Check-in date cannot be in the past.";
    }
    if ($checkout <= $checkin) {
        $errors[] = "Check-out date must be after the check-in date.";
    }
}

if (!empty($errors)) {
    foreach ($errors as $e) {
        echo "<p class='error'>" . htmlspecialchars($e) . "</p>";
    }
    exit;
}

$nights = ($checkout - $checkin) / 86400;
$rate = $rates[$room];
$total = $nights * $rate;

echo "<h2>Booking summary</h2>";
echo "<p>Room: " . ucfirst($room) . " ($" . $rate . "/night)</p>";
echo "<p>Nights: " . $nights . "</p>";
echo "<p>Total cost: $" . number_format($total, 2) . "</p>";
if ($total > $budget) {
    echo "<p class='error'>The total exceeds your budget of $" . number_format($budget, 2) . ".</p>";
} else {
    echo "<p>This stay fits within your budget.</p>";
}
?>
